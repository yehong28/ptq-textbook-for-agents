# MC-MoE: Mixture Compressor for Mixture-of-Experts LLMs Gains More

- **Title check (p.1)**: the title block on page 1 reads "Mixture Compressor for Mixture-of-Experts LLMs Gains More" (set in small capitals). This is the paper named in the task. The "MC-MoE:" prefix used by the task, the arXiv listing and this project's filenames is not printed in the title block. Inside the PDF the method is called MC; the string MC-MoE occurs only in the code URL (p.1), the Fig. 1(a) legend (p.2) and Appendix A.9 (p.20).
- **PDF**: `ptq/inbox/pdf/MC-MoE.pdf`, 21 pages (count confirmed with pypdf).
- **Authors (p.1)**: Wei Huang*, Yue Liao*, Jianhui Liu, Ruifei He, Haoru Tan, Shiming Zhang†, Hongsheng Li, Si Liu†, Xiaojuan Qi† (* equal contribution, † corresponding author).
- **Affiliations (p.1)**: 1 The University of Hong Kong (Huang, J. Liu, He, Tan, Zhang, Qi); 2 The Chinese University of Hong Kong (Liao, Li); 3 Beihang University (S. Liu); 4 Centre for Perceptual and Interactive Intelligence, Hong Kong (Liao, Li).
- **Venue (running head on every page, p.1)**: conference paper at ICLR 2025.
- **arXiv stamp (p.1 margin)**: arXiv:2410.06270v2 [cs.LG], 22 Feb 2025. v1 was not read.
- **Code (p.1)**: https://github.com/Aaronhuang-778/MC-MoE (not opened; nothing below comes from the repository).

## Read coverage

- 21 pages. Read in full: pp.1-10 (abstract, Sec. 1-5, Tables 1-4, Figs. 1-8), the acknowledgments on p.11, and pp.15-21 (Appendix A.1-A.9, Tables 5-14, Eqs. 7-10, Figs. 9-10). Skimmed: references pp.11-14 (read as a list; entries checked only where cited here).
- How: both text and rendered PDF. Prose from the page-marked text (`ptq/inbox/text/MC-MoE.txt`). All seven 3-page chunks under `ptq/inbox/text/2410.06270/` were opened as PDFs, and every equation (1)-(10) and every table (1-14) was re-read from the rendered page. The text layer garbles Eqs. 4, 6, 8 and 10 and contains nothing of Figs. 5-8 and 10 beyond their captions.
- Figures: Figs. 1(a), 3 (all six maps), 5, 6, 7, 8, one of the three Fig. 9 images and three of the nine Fig. 10 panels (1.57, 2.05, 2.54 bits) were also viewed as the raster images embedded in the PDF (extracted locally with pypdf), which made legends, axis ticks and panel titles legible. The other two Fig. 9 images were checked by counting coloured pixels. All nine Fig. 10 panels were decoded programmatically from the embedded images: they contain exactly three cell colours (the 1, 2, 3 of the colour bar) and every block sums to its panel's budget, so the decoding is exact. Figs. 2 and 4 were seen on the page render only.
- Not recoverable: no point or cell values are printed in Figs. 1(a), 3, 4, 5, 6, 7 or 8, so none are quoted as data. Statements about curve order or cell patterns are marked as visual readings. Numbers attributed to those figures come from the prose or from tables. Fig. 10 is different: its cells take one of three discrete values, so the counts I derive from it are exact, but they are my decoding, not numbers the paper prints.
- Oddities in the embedded rasters (no effect on any number): the raster under Fig. 1(a) carries a perplexity y-label and a model-size x-label that the page covers with the MMLU and activated-parameter labels (I follow the page). Two of the six Fig. 3 rasters keep an internal loss-map title although the page labels them weight-score and activation-frequency maps. Fig. 9 shows four panels but p.17 embeds three distinct images; the all-green one serves both the 2.54-bit and the 2.05-bit panel.
- Every table with an average or a delta column was checked arithmetically. Mismatches are listed under "Internal inconsistencies".
- No text addressed to a reader or agent was found in the PDF.
- Tags: **[Mine]** = my derivation, arithmetic, visual reading or judgement, not a statement of the paper. **[FROM MEMORY]** = recalled, not in the PDF.

## Core problem

MoE LLMs run only a few experts per token but must keep all of them in memory. For Mixtral 8×7b the paper says one A100-80GB cannot hold the model (p.1, Fig. 1(b)), that experts are more than 96% of the weights (p.4) and 33 times the attention parameters (p.2). Two costs are targeted: the stored expert weights (memory, loading time) and the second activated expert of each token (compute) (p.1).

What fails without the method, in the paper's own numbers for Mixtral 8×7b:

- **Uniform low-bit quantization of experts.** Uniform 2-bit GPTQ: eight-task average 42.67 against 71.29 at 16 bits (Table 2, p.8); WikiText2 perplexity 16.38 against 3.84 (Table 7, p.16); GSM8K, HumanEval and NIAH all 0.00 (Table 9, p.18). Uniform 3-bit holds up (69.09) but is larger.
- **Earlier MoE mixed precision.** BSP (Li et al., 2024), which sets whole MoE layers to 4 or 2 bits, reaches 49.07 average and perplexity 13.61 at 2.54 bits (Tables 2, 7).
- **Dynamic expert skipping by routing weight alone** (Lu et al., 2024): about 15% less compute for about 10% worse performance (p.7). The paper attributes this to an effect it names attention decay: once an important token loses an expert in block 14, its attention column fades in block 15 (Fig. 4, p.6; one head, one example).

Claimed fix, training-free, two stages (pp.1-2; Fig. 2, p.4):

- **PMQ, Pre-Loading Mixed-Precision Quantization.** In every MoE block each expert gets 1, 2 or 3 bits. The assignment minimises a cost that multiplies the expert's activation frequency, its mean routing weight and the output error measured when that expert alone is quantized, under a fixed average for the block. The experts are then quantized with GPTQ; attention and gating weights get 4 bits.
- **ODP, Online Dynamic Pruning.** At inference a token's second expert is skipped when its routing weight is small relative to the first, except for the 2% of tokens ranked most important by feature norm times received attention.

Headline claims (abstract, p.1): at 2.54 bits "MC compresses 76.6% of the model" with a 3.8-point average loss on eight benchmarks; ODP removes a further 15% of activated parameters for less than 0.6% loss; the compressed Mixtral 8×7b beats 16-bit LLaMA2-13b. Which of these the tables support is checked under Results and Limitations.

## Mathematics

The paper has no theorem, lemma or proof. Its formal content is Eqs. 1-10 and three unnumbered definitions.

### MoE layer (Eq. 1, p.4)

$N$ experts per layer; the gate $G(\mathbf t)$ produces routing scores and the top $k<N$ are used (p.3). For Mixtral, 8 experts and top-2:

$$\mathbf y=\sum_{w_i\in \mathrm{Top}\text{-}2\{G(\mathbf t)\}} w_i\,E_i(\mathbf t)$$

Not stated: whether the two weights are renormalised to sum to one. [FROM MEMORY] Mixtral applies the softmax over the two selected logits, so $w_0+w_1=1$.

### Quantization objective (Eq. 2, p.4)

Weights in $[\mathbf W_{min},\mathbf W_{max}]$ are mapped to an integer range printed as $[0,1,\dots,2^{B}]$ for $B$ bits ([Mine] a $B$-bit grid ends at $2^{B}-1$). Layer-wise reconstruction for $\mathbf W\in\mathbb R^{in\times out}$:

$$\arg\min_{\mathbf W^{q}}\ \lVert \mathbf W\mathbf X-\mathbf W^{q}\mathbf X\rVert_2^2$$

solved with GPTQ, Hessian $\mathbf H=2\mathbf X\mathbf X^{\top}$ and error compensation (p.4). No quantizer formula is given for the 2-bit and 3-bit experts: step, zero point, symmetric or asymmetric, and group size are all absent (the Table 4 caption mentions a scaling factor and a zero factor per quantizer).

[FROM MEMORY; see `GPTQ.md`] For one output row $\mathbf w$ the loss is $\tfrac12\,\delta\,\mathbf H\,\delta^{\top}$ with $\delta=\mathbf w-\mathbf w^{q}$; GPTQ fixes one column $q$ at a time and adds $-\frac{w_q-\mathrm{quant}(w_q)}{[\mathbf H^{-1}]_{qq}}[\mathbf H^{-1}]_{q,:}$ to the weights not yet quantized. The paper restates none of this.

### Expert significance (Sec. 3.2.1, p.5; unnumbered)

On a C4 calibration set of size $N$, run through the 16-bit model:

$$\phi_i=\frac{n_i}{N},\qquad w_i=\frac{\sum_{j=1}^{N}\sigma_j}{N},\qquad \text{significance}=\phi_i^{\alpha}\,w_i^{\beta}$$

$n_i$ is the number of times expert $i$ is activated, $\sigma_j$ its routing weight in the $j$-th inference, $\alpha,\beta$ hyperparameters.

Ambiguities: (i) $N$ is not defined as sequences, tokens or activations, and the same letter is the expert count on p.3. (ii) $w_i$ here is a calibration average, while $w_i$ in Eq. 1 is a per-token weight. (iii) [Mine] If the sum runs over all $N$ inferences with $\sigma_j=0$ when the expert is not selected, then $w_i=\phi_i\cdot\bar w_i$ with $\bar w_i$ the mean weight when active, so $w_i$ already contains $\phi_i$. (iv) [Mine, from the colour-bar ticks of the embedded Fig. 3 images] on C4 both the frequency map and the weight map span about 0.04 to 0.16, i.e. values around 1/8, which fits a normalisation in which the eight experts of a layer sum to one.

### Sensitivity (Eq. 3, p.5)

$$\epsilon_{i,j}=\big\lVert \mathcal F(\theta)-\mathcal F\big(\theta[e_i\rightarrow Q(e_i,j)]\big)\big\rVert_F$$

the Frobenius distance between the output with no expert quantized and the output with only expert $e_i$ quantized to $j$ bits. The surrounding text calls $\mathcal F$ both the output activations of the MoE layer and the output of the model, so it is not clear whether the probe is local or end to end. Also not stated: which quantizer $Q$ the probe uses (GPTQ or plain rounding) and on which data.

### Bit allocation (Eq. 4, p.6)

For a block with $n$ experts, target average $k$, bit choices $\{1,2,3\}$, binary $x_{ij}$ (expert $i$ gets $j$ bits):

$$\min_{x}\ \sum_{i=1}^{n}\sum_{j=1}^{3}\phi_i^{\alpha}\,w_i^{\beta}\,\big(\epsilon_{i,j}\,x_{ij}\big)^{\gamma}$$

$$\text{s.t.}\quad \sum_{i=1}^{n}\sum_{j=1}^{3} j\,x_{ij}=n\,k,\qquad \sum_{j=1}^{3}x_{ij}=1\ \ \forall i,\qquad \sum_{i=1}^{n}x_{i3}\ge 1,\qquad \sum_{i=1}^{n}x_{i2}\ge 1,\qquad x_{ij}\in\{0,1\}$$

The last two inequalities force at least one 3-bit and one 2-bit expert per block, justified as protecting key experts; $\gamma$ is a weighting hyperparameter (p.6). The paper says the solve takes about a second (p.6). The remaining attention and gating weights go to 4 bits, said to add no more than 0.05 bits to the average (p.6).

My derivations and checks [Mine]:

(a) **It is a 0-1 linear program.** For binary $x$ and $\gamma>0$, $(\epsilon x)^{\gamma}=\epsilon^{\gamma}x$, so the objective is $\sum_{ij}c_{ij}x_{ij}$ with $c_{ij}=\phi_i^{\alpha}w_i^{\beta}\epsilon_{i,j}^{\gamma}$: a multiple-choice knapsack with an equality budget. The abstract and p.2 call it Linear Programming, pp.5-6 Integer Programming; the integrality is essential.

(b) **The feasible set is tiny.** Let $a,b,c$ be the number of experts at 3, 2, 1 bits. Then $a+b+c=n$ and $3a+2b+c=nk$ give $2a+b=n(k-1)$ with $a,b\ge1$. For $n=8$ and total expert bits $T=nk$:

| $T$ | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| allowed $(a,b,c)$ | (1,2,5) | (1,3,4) (2,1,5) | (1,4,3) (2,2,4) | (1,5,2) (2,3,3) (3,1,4) | (1,6,1) (2,4,2) (3,2,3) | (1,7,0) (2,5,1) (3,3,2) (4,1,3) | (2,6,0) (3,4,1) (4,2,2) | (3,5,0) (4,3,1) (5,1,2) | (4,4,0) (5,2,1) |
| assignments | 168 | 448 | 700 | 1008 | 1036 | 1016 | 728 | 504 | 238 |

At $T=12$ every block is forced to one 3-bit, two 2-bit and five 1-bit experts, so 62.5% of expert weights are binary and the program only decides which expert gets what. Exhaustive search or a dynamic program over (expert, bits used) is exact, which makes the one-second solve unsurprising. The decoded Fig. 10 maps confirm these compositions and show which ones the solver picks (table under Ablations).

(c) **The nine reported bit-widths are the nine integer budgets $T=12..20$.** Fig. 10's panel titles pair model averages 1.57, 1.69, 1.81, 1.94, 2.05, 2.2, 2.3, 2.42, 2.54 with total expert bits 12 to 20 (p.21). From Table 4's 16-bit sizes, total = $A+8E$ = 96.80 GB and activated = $A+2E$ = 26.31 GB give one expert set $E=11.75$ GB and non-expert weights $A=2.81$ GB, a non-expert share $p=2.91\%$ (expert-to-rest ratio 33.4, matching the 33 times on p.2). With non-expert weights at 4 bits the model average is $(1-p)k+4p$: 1.573, 1.694, 1.815, 1.937, 2.058, 2.179, 2.301, 2.422, 2.544. These reproduce the printed labels (largest gap 0.02, at 2.2). The overhead $p(4-k)$ is 0.073 at 1.57 bits, 0.058 at 2.05, 0.051 at 2.30, 0.047 at 2.42 and 0.044 at 2.54, so the stated bound of 0.05 holds only for the two largest budgets.

(d) **The cost counts the routing statistics three times.** Suppose $\mathcal F$ is the MoE-layer output and the gate and the layer input are unchanged during the probe. With $T_i$ the tokens routed to expert $i$ ($|T_i|=n_i$), quantizing only expert $i$ changes the output of token $t\in T_i$ by $w_i(t)\big(\hat E_i^{(j)}(t)-E_i(t)\big)$ and of no other token, hence

$$\epsilon_{i,j}^{2}=\sum_{t\in T_i} w_i(t)^2\,\big\lVert \hat E_i^{(j)}(t)-E_i(t)\big\rVert^2 = n_i\,\overline{w_i^{2}}\;d_{i,j}^{2}$$

where $\overline{w_i^2}$ is the mean squared routing weight over $T_i$ and $d_{i,j}^2$ the routing-weighted mean squared error of the expert's own output. So $\epsilon$ already grows with frequency and routing weight, and

$$c_{ij}=\phi_i^{\alpha}\,w_i^{\beta}\,\big(n_i\,\overline{w_i^2}\big)^{\gamma/2}\,d_{i,j}^{\gamma}\ \propto\ \phi_i^{\,\alpha+\beta+\gamma/2}\ \bar w_i^{\,\beta}\ \big(\overline{w_i^2}\big)^{\gamma/2}\ d_{i,j}^{\gamma}$$

using $w_i=\phi_i\bar w_i$ from ambiguity (iii). With $\alpha=\beta=1,\gamma=2$ the frequency enters cubed. Rarely used experts are pushed to 1 bit almost regardless of how badly they quantize. If $\mathcal F$ is the final model output the identity is only approximate, but the routing statistics still enter through the layer perturbation. This fits the ablation in which the Frobenius term alone is close to PMQ above 2 bits (Fig. 6).

(e) **Only within-block ratios matter, and every block gets the same budget.** Scaling all $c_{ij}$ of a block leaves the solution unchanged, in line with the paper's wording about relative importance within a block (p.5). There is no allocation across blocks: the second MoE layer, which the paper singles out for the highest expert-drop losses in Fig. 3 (p.5), receives the same $nk$ bits as any other.

### Online pruning rule (Eq. 5, p.6)

$$\Big\{\,w_0=0,\ w_1=1,\quad w_0,w_1\in \mathrm{Top}\text{-}2\{G(\mathbf t)\}\ \Big|\ \frac{w_1}{w_0}<\mu\Big\}$$

$\mu$ is a threshold per MoE layer, set to the median of $w_1/w_0$ on calibration data, following Lu et al. (2024) (pp.6-7).

[Mine] Reading: Table 12 sweeps $\mu$ from 0.4 to 0.7, so the ratio is below one and $w_1$ is the smaller weight; the text says only the primary expert is kept (p.7). Read literally, Eq. 5 zeroes $w_0$, the larger one. The intended rule is: drop the lower-weight expert and give the remaining one weight 1.

[Mine] Size of the perturbation, assuming $w_0+w_1=1$: $\mathbf y'-\mathbf y=w_1\,(E_0-E_1)$ and $w_1=r/(1+r)$ for $r=w_1/w_0$, so

$$\lVert \mathbf y'-\mathbf y\rVert=\frac{r}{1+r}\,\lVert E_0(\mathbf t)-E_1(\mathbf t)\rVert<\frac{\mu}{1+\mu}\,\lVert E_0(\mathbf t)-E_1(\mathbf t)\rVert$$

The factor is 0.286, 0.333, 0.375, 0.412 for $\mu$ = 0.4, 0.5, 0.6, 0.7. The rule bounds the mixing weight, not the error: at the threshold up to about a third of the disagreement between the two experts is discarded.

### Token importance (Eq. 6, p.7)

$$I_j=\lVert \mathbf t_j\rVert_1\cdot\frac{\sum_{j\le i\le L}\mathbf A_{j,i}}{L-j},\qquad \mathbf A=\mathrm{softmax}\!\Big(\frac{K^{\top}Q}{\sqrt{d_k}}\Big)$$

$L$ is the input length and $\mathbf A$ the attention map of the same block. The metric is credited to Guo et al. (2024). The most important tokens are exempt from pruning; the experiments use 2% (p.7, p.9).

[Mine] Notes: (i) $\mathbf A_{j,i}$ is the attention that query $i$ pays to key $j$, so the sum is the column mass token $j$ receives from itself and all later tokens, the column pattern of Fig. 4. (ii) The sum has $L-j+1$ terms but is divided by $L-j$: undefined for the last token and biased upward for late tokens. (iii) The text calls $I_j$ the importance of the $i$-th token (index slip). (iv) Not stated: how heads are combined, which tensor $\mathbf t_j$ is (Fig. 2(b) labels the product as an $\ell_1$ norm times $\mathbf A$), and whether the top 2% is taken per sequence, per batch or per layer. (v) The score needs attention from later tokens. It exists in a full-sequence forward pass but not for the token being generated in cached autoregressive decoding.

### One-bit experts (App. A.2, Eqs. 7-10, pp.15-16)

$$\mathbf B=\mathrm{sign}(\mathbf W)\ \ (7),\qquad \mathrm{sign}(x)=\begin{cases}1 & x\ge 0\\ -1 & \text{otherwise}\end{cases}\ \ (8),\qquad \widetilde{\mathbf B}=\frac{\mathrm{sign}(\mathbf W)+1}{2}\in\{0,1\}^{d\times m}\ \ (9)$$

$$s\cdot\mathbf x\mathbf B=s\Big(\sum_{j:\,\widetilde{\mathbf B}_{ij}=1}^{d}\mathbf x_j-\sum_{j:\,\widetilde{\mathbf B}_{ij}=0}^{d}\mathbf x_j\Big),\quad i=1,\dots,m\ \ (10),\qquad s=\frac{\lVert\mathbf W\rVert_{\ell_1}}{d\times m}$$

with $\mathbf W\in\mathbb R^{d\times m}$, $\mathbf x\in\mathbb R^{1\times d}$ and one scale $s$ per binary matrix (Rastegari et al., 2016). Eq. 9 exists so that each element occupies one stored bit. The paper counts $dm$ multiplications and $(d-1)m$ additions for the dense product against $m$ multiplications and $(d-1)m$ additions for the binary one, and labels these $O(m^2)$ and $O(m)$ (p.16).

[Mine] Fill-ins: (i) $s$ is the least-squares scale: $\lVert\mathbf W-s\mathbf B\rVert_F^2=\lVert\mathbf W\rVert_F^2-2s\lVert\mathbf W\rVert_{\ell_1}+s^2dm$ is minimised at $s=\lVert\mathbf W\rVert_{\ell_1}/(dm)$. (ii) Eq. 10 equals $s\big(2\sum_{j:\widetilde{\mathbf B}_{ij}=1}\mathbf x_j-\sum_j\mathbf x_j\big)$, one masked sum plus a total shared by all outputs. (iii) The index order is inconsistent: with $\mathbf W\in\mathbb R^{d\times m}$ the $i$-th output sums over $\mathbf B_{ji}$, not $\mathbf B_{ij}$. (iv) The additions are unchanged, so the operation count stays $O(dm)$; only multiplications drop. (v) Not stated: how a sign quantizer with one scalar is combined with GPTQ's column-wise error compensation, and whether the scale is really per matrix rather than per row or group.

### ODP overhead (App. A.9, p.19)

For $n$ tokens of width $m$ the importance computation is counted as $n^2+n+mn+n\log n$ operations (attention sum, $\ell_1$ norm, top-k). The saving is counted as $0.15\,n\,(2mm_1+2m_1^2+2m_1m)$ for an expert described as three linear layers of shapes $m\times m_1$, $m_1\times m_1$, $m_1\times m$. [FROM MEMORY] Mixtral's expert has three projections 4096→14336, 4096→14336 and 14336→4096; there is no $m_1\times m_1$ layer, so the printed count overstates the expert cost. The conclusion that the importance cost is small in operation count does not depend on it.

## Algorithm

There is no algorithm box. Reconstructed from Sec. 3.2, 3.3, 4 and App. A.2, A.9:

```
PMQ (offline)
input : FP16 MoE model; calibration set C (C4, 128 sequences x 2048 tokens);
        expert bit budget per block T = n*k (n = 8, T in 12..20); exponents alpha, beta, gamma
1. run C through the FP16 model; for each block and expert i record
       n_i (times selected) and the sum of its routing weights
       -> phi_i = n_i / N,  w_i = sum(sigma) / N
2. for each block, expert i, bit-width j in {1,2,3}:
       quantize expert i alone to j bits and measure
       eps[i][j] = || F(theta) - F(theta with e_i -> Q(e_i, j)) ||_F          (Eq. 3)
3. for each block solve Eq. 4 over x[i][j] in {0,1}:
       minimise  sum_i sum_j phi_i^alpha * w_i^beta * eps[i][j]^gamma * x[i][j]
       s.t. one bit-width per expert, bits sum to T, >= one 3-bit and >= one 2-bit expert
4. quantize each expert with GPTQ at its assigned bit-width (1-bit: sign and one scale, Eqs. 7-10);
   quantize attention and gating weights to 4 bits
5. store with the HQQ tooling; 1-bit weights as {0,1} (Eq. 9)

ODP (online, every MoE layer)
offline : mu_l = median over calibration tokens of w1/w0 in layer l
online, for the tokens of the current forward pass:
1. A <- attention probabilities of this block
   I_j <- ||t_j||_1 * mean attention received by token j                      (Eq. 6)
2. protected <- top 2% of tokens by I_j
3. token not protected and w1/w0 < mu_l : run only the top-1 expert, weight 1  (Eq. 5)
   otherwise                            : run both experts as usual
```

Costs the paper gives:

- Step 3: about a second (p.6).
- Step 4 with GPTQ: Mixtral 8×7b within 90 minutes (p.4, p.16). With OmniQuant instead: about 480 minutes (p.17).
- Compression hardware: two A100-80GB for 8×7b, four for 8×22b (p.7).
- ODP: the operation count above (p.19). End-to-end latency in Tables 4, 13, 14.

Costs the paper does not give: steps 1 and 2, memory during compression, and the time for 8×22b. [Mine] As written, step 2 needs $3n$ single-expert quantize-and-evaluate probes per block, 32 × 8 × 3 = 768 for Mixtral 8×7b and 56 × 8 × 3 = 1344 for 8×22b. ODP step 1 needs explicit attention probabilities, which fused attention kernels do not return.

## Experimental setup

- **Models (Table 1, p.7)**:

| Model | Size | Act Size | Blocks | Hidden | Experts |
|---|---|---|---|---|---|
| Mixtral 8×7b | 49b | 13b | 32 | 4096 | 8 |
| Mixtral 8×22b | 141b | 39b | 56 | 6144 | 8 |

  Dense references in Table 4: LLaMA2-7b and LLaMA2-13b at 16 bits. Fig. 1 also plots LLaMA1-7/13/33b, LLaMA2-7/13/34b, Phi2-2.7B, Gemma-2b, Gemma2-2.6b (panel a), LLaMA3-8b and DeepSeek-16b (panel b); none of these has a table entry.
- **Bit widths**: experts mixed at 1, 2, 3 bits; model averages 1.57, 1.69, 1.81, 1.94, 2.05, 2.20, 2.30, 2.42, 2.54 (Tables 2, 5-7; Fig. 10). Baselines at uniform 2.00 and 3.00. Reference 16.00.
- **What is quantized**: weights only. Experts at 1 to 3 bits; attention and gating (router) at 4 bits (p.6, p.7). Activations and the KV cache are never mentioned and are left in floating point. Embeddings, output head and norms are not mentioned.
- **Granularity**: one bit-width per expert per block; the average is fixed per block (p.6, Fig. 10). Inside a matrix the granularity is not stated (GPTQ is described as group-wise on p.4, no group size). The 1-bit format uses one scale per matrix (p.16).
- **Calibration**: C4, 128 randomly drawn sequences of 2048 tokens, for the allocation statistics (p.7). The GPTQ step is said to follow the GPTQ procedure (p.7); its data are not stated separately ([Mine] presumably the same set). OmniQuant variant: 256 C4 sequences (p.17). ODP thresholds: calibration data, unspecified (pp.6-7). The MATH dataset is used only for the Fig. 3 analysis (p.5).
- **Evaluation**: WikiText2 perplexity (p.7). Eight tasks, described as zero-shot, through the EleutherAI LM Harness: PIQA, ARC-e, ARC-c, BoolQ, HellaSwag, Winogrande, MathQA, MMLU (Table 2). MMLU five-shot (Table 3). GSM8K, HumanEval pass@10 and Needle-in-a-Haystack (Table 9). Not stated: perplexity context length, harness version, prompts, decoding settings. [Mine, from the embedded Fig. 9 image] the NIAH grid is token limit 4000 to 32000 in steps of 2000 by depth 0 to 100% in steps of 10 (15 × 11 cells), score 0 to 1.
- **Baselines and where the numbers come from**:
  - Uniform 2-bit and 3-bit: GPTQ, the authors' runs (Table 2 caption, p.8). The bit-width of attention and gating in these runs is not stated.
  - BSP (Li et al., 2024): reproduced by the authors from the official repository and re-evaluated under their settings because the original paper lacks some datasets; 25% of MoE layers at 4 bits and the rest at 2 bits, labelled 2.54 bits (Table 2 caption, p.8). BSP's base quantizer is not stated.
  - Hessian: the HAWQ-V2 metric (Dong et al., 2020) used as the allocation criterion in the same pipeline (p.8, p.15). How it is computed per expert is not described.
  - Fig. 5-6 only: random allocation, activated weight alone, activated frequency alone, Frobenius norm alone.
  - ODP comparisons: weight-only pruning with the median threshold (Lu et al., 2024), fixed thresholds (Table 12), and pruning by token kurtosis, variance or mean (Table 11). All are the authors' runs.
  - LLaMA2 rows in Table 4: no source stated.
- **Hardware**: compression as above. Inference: 16-bit Mixtral 8×7b on two A100-80GB and 8×22b on four; quantized models on one A100-80GB (Table 4 caption, p.10); one RTX 3090 in Table 14. Storage and dequantization through HQQ (Badri & Shaji, 2024) with an adapted CUDA kernel (p.10, p.19).
- **Seeds / repeats**: none reported.

## Results

Bold face of the original tables is not reproduced. All rows are Mixtral 8×7b unless a model is named.

### Tables 2 and 5 (p.8, p.15): eight benchmarks

Table 5 repeats the 16-bit, Hessian 2.54 / 2.05 / 1.57 and all PMQ rows of Table 2 unchanged and adds six Hessian rows. "Loss" is the subscript printed in Table 2; it equals 71.29 minus the printed average, in points ([Mine], checked for every row). The last column is my recomputed mean of the eight printed cells.

| Method | Bits | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | MMLU | Avg. (printed) | Loss (printed) | Mean of 8 cells [Mine] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16-bit | 16.00 | 85.20 | 84.01 | 57.17 | 85.35 | 81.48 | 75.93 | 39.29 | 67.88 | 71.29 | | 72.04 |
| Uni | 3.00 | 82.10 | 78.58 | 55.80 | 82.94 | 79.28 | 74.19 | 39.26 | 60.58 | 69.09 | 2.2 | 69.09 |
| Uni | 2.00 | 61.98 | 47.20 | 25.71 | 62.39 | 41.91 | 53.22 | 22.79 | 30.36 | 42.67 | 28.6 | 43.20 |
| BSP | 2.54 | 68.23 | 54.97 | 28.38 | 68.16 | 55.61 | 62.19 | 24.07 | 27.74 | 49.07 | 22.2 | 48.67 |
| Hessian | 2.54 | 80.21 | 76.38 | 51.20 | 81.11 | 78.05 | 72.97 | 35.27 | 56.21 | 67.18 | 4.1 | 66.43 |
| Hessian | 2.42 | 78.81 | 73.97 | 47.58 | 81.04 | 77.72 | 72.77 | 33.01 | 52.16 | 64.23 | | 64.63 |
| Hessian | 2.30 | 79.21 | 72.41 | 46.70 | 79.15 | 76.38 | 71.25 | 31.97 | 50.60 | 63.47 | | 63.46 |
| Hessian | 2.20 | 78.46 | 72.98 | 46.66 | 77.29 | 75.31 | 70.22 | 31.84 | 45.29 | 62.25 | | 62.26 |
| Hessian | 2.05 | 75.32 | 67.26 | 45.01 | 70.29 | 71.90 | 69.11 | 31.07 | 40.85 | 58.85 | 12.4 | 58.85 |
| Hessian | 1.94 | 75.41 | 64.02 | 43.19 | 67.75 | 69.18 | 68.27 | 28.58 | 36.99 | 56.67 | | 56.67 |
| Hessian | 1.81 | 71.96 | 60.81 | 37.72 | 68.27 | 63.29 | 65.46 | 26.27 | 32.58 | 53.30 | | 53.30 |
| Hessian | 1.69 | 69.88 | 60.37 | 35.64 | 70.06 | 59.60 | 58.43 | 26.05 | 32.11 | 51.39 | | 51.52 |
| Hessian | 1.57 | 65.26 | 52.12 | 21.84 | 68.21 | 52.91 | 50.32 | 24.99 | 31.58 | 45.91 | 25.4 | 45.90 |
| PMQ | 2.54 | 80.52 | 77.10 | 51.28 | 82.54 | 79.03 | 73.95 | 39.18 | 56.37 | 67.50 | 3.8 | 67.50 |
| PMQ | 2.42 | 80.36 | 75.76 | 50.17 | 80.00 | 78.13 | 73.09 | 34.97 | 53.22 | 65.71 | 5.6 | 65.71 |
| PMQ | 2.30 | 83.11 | 73.59 | 47.78 | 80.83 | 76.48 | 73.14 | 33.84 | 52.54 | 64.91 | 6.4 | 65.16 |
| PMQ | 2.20 | 79.05 | 73.70 | 47.87 | 74.56 | 76.63 | 72.77 | 34.24 | 47.73 | 63.29 | 8.0 | 63.32 |
| PMQ | 2.05 | 79.16 | 73.06 | 48.38 | 80.58 | 74.95 | 71.27 | 31.79 | 46.80 | 63.25 | 8.0 | 63.25 |
| PMQ | 1.94 | 76.88 | 68.48 | 45.48 | 75.23 | 72.05 | 72.61 | 31.16 | 40.93 | 60.35 | 10.9 | 60.35 |
| PMQ | 1.81 | 76.93 | 66.67 | 43.60 | 75.50 | 70.50 | 69.85 | 28.68 | 40.71 | 59.06 | 12.2 | 59.06 |
| PMQ | 1.69 | 75.41 | 64.14 | 40.61 | 68.96 | 67.01 | 68.03 | 28.04 | 37.14 | 56.17 | 15.1 | 56.17 |
| PMQ | 1.57 | 72.42 | 62.46 | 37.88 | 73.55 | 63.17 | 66.38 | 26.80 | 32.25 | 54.49 | 16.8 | 54.36 |

Readings [Mine]:

- PMQ at 2.05 bits against uniform 2.00: 63.25 against 42.67, +20.58 points for 0.05 more bits.
- Uniform 3.00 is 1.59 points above PMQ at 2.54 (69.09 against 67.50) for 0.46 more bits. There is no PMQ row at 3 bits and no uniform row between 2 and 3.
- PMQ minus Hessian on the printed averages, from 2.54 down to 1.57 bits: +0.32, +1.48, +1.44, +1.04, +4.40, +3.68, +5.76, +4.78, +8.58. Hessian wins 3 of 72 single cells, all BoolQ (2.42, 2.20, 1.69 bits).
- The 3.8-point average at 2.54 bits hides the spread: MMLU −11.51, ARC-e −6.91, ARC-c −5.89, PIQA −4.68, BoolQ −2.81, HellaSwag −2.45, Winogrande −1.98, MathQA −0.11.
- Not monotone in bits: PIQA is 83.11 at 2.30 against 80.52 at 2.54; BoolQ is 74.56 at 2.20 against 80.58 at 2.05, and 68.96 at 1.69 against 73.55 at 1.57. Single-task noise of several points is present and no variance is reported.
- The printed average differs from the mean of the printed cells in 9 of 22 rows by 0.03 to 0.76, including the 16-bit reference (71.29 printed, 72.04 recomputed). Details under "Internal inconsistencies".

### Tables 3 and 6 (p.9, p.16): MMLU five-shot

| Method | Bits | Accuracy % | Loss printed in Table 3 | Loss printed in Table 6 |
|---|---|---|---|---|
| 16-bit | 16.00 | 70.60 | | |
| Uni | 2.00 | 34.05 | 36.6 | 28.4 |
| BSP | 2.54 | 31.57 | 39.0 | 30.9 |
| Hessian | 2.54 | 58.22 | 12.4 | 4.2 |
| Hessian | 2.42 | 54.09 | | 8.3 |
| Hessian | 2.30 | 51.37 | | 11.1 |
| Hessian | 2.20 | 47.01 | | 15.4 |
| Hessian | 2.05 | 43.51 | 27.1 | 18.9 |
| Hessian | 1.94 | 38.62 | | 23.8 |
| Hessian | 1.81 | 33.87 | | 28.9 |
| Hessian | 1.69 | 33.04 | | 29.4 |
| Hessian | 1.57 | 31.96 | 38.6 | 30.49 |
| PMQ | 2.54 | 61.19 | 9.4 | 1.3 |
| PMQ | 2.42 | 58.30 | | 4.2 |
| PMQ | 2.30 | 55.08 | | 7.4 |
| PMQ | 2.20 | 50.70 | | 11.8 |
| PMQ | 2.05 | 49.84 | 20.8 | 12.6 |
| PMQ | 1.94 | 45.98 | | 16.5 |
| PMQ | 1.81 | 41.67 | | 20.8 |
| PMQ | 1.69 | 38.35 | | 24.0 |
| PMQ | 1.57 | 33.44 | 37.2 | 29.0 |

[Mine] Table 3's losses equal 70.60 minus the accuracy. Table 6's losses are consistent with a reference near 62.45, not with the 70.60 printed in the same table, and should be ignored. With four answer options chance is 25%, so uniform 2-bit, BSP and both methods at 1.57 bits (31.57 to 34.05) are within 7 to 9 points of chance.

### Table 7 (p.16): WikiText2 perplexity

| Bits | 16.00 | 2.54 | 2.42 | 2.30 | 2.20 | 2.05 | 1.94 | 1.81 | 1.69 | 1.57 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16-bit | 3.84 | | | | | | | | | |
| Hessian | | 5.41 | 5.81 | 5.86 | 6.58 | 6.65 | 7.88 | 8.45 | 10.18 | 14.20 |
| PMQ | | 5.09 | 5.25 | 5.45 | 5.72 | 5.91 | 6.49 | 6.81 | 7.78 | 8.50 |

Uniform 2.00: 16.38. BSP 2.54: 13.61. The Hessian rows for 6.65 and 7.88 are labelled 1.05 and 1.97 bits in the PDF; by position they are the 2.05 and 1.94 settings. No uniform 3-bit perplexity is printed. [Mine] PMQ perplexity relative to 16-bit: ×1.33 at 2.54 bits, ×1.54 at 2.05, ×2.21 at 1.57.

### Table 4 (p.10): size, activated size, speed, and the dense comparison

The Params column includes quantizer parameters; activated size and speedup are measured on C4 (caption).

| Model | Bits | Config | LM-Eval % | Params (GB) | Act Params (GB) | Speedup |
|---|---|---|---|---|---|---|
| LLaMA2-7b | 16.00 | dense | 61.52 | 13.48 | 13.48 | |
| LLaMA2-13b | 16.00 | dense | 65.19 | 26.03 | 26.03 | |
| Mixtral 8×7b | 16.00 | | 71.29 | 96.80 | 26.31 | 1.00× |
| | 2.00 | uniform | 42.67 | 13.61 | 3.70 | 1.72× |
| | 2.54 | PMQ | 67.50 | 16.24 | 4.53 | 1.63× |
| | 2.54 | PMQ+ODP | 66.94 | 16.24 | 3.96 | 1.71× |
| | 2.05 | PMQ | 63.25 | 13.41 | 3.73 | 1.67× |
| | 2.05 | PMQ+ODP | 62.68 | 13.41 | 3.23 | 1.80× |
| | 1.57 | PMQ | 54.49 | 10.82 | 2.94 | 1.82× |
| | 1.57 | PMQ+ODP | 53.77 | 10.82 | 2.55 | 1.89× |
| Mixtral 8×22b | 16.00 | | 76.33 | 281.24 | 76.49 | 1.00× |
| | 2.00 | uniform | 50.44 | 38.08 | 10.35 | 1.95× |
| | 2.54 | PMQ | 72.08 | 46.58 | 12.66 | 1.77× |
| | 2.54 | PMQ+ODP | 71.21 | 46.58 | 10.96 | 1.82× |
| | 2.05 | PMQ | 67.94 | 38.35 | 10.42 | 1.80× |
| | 2.05 | PMQ+ODP | 66.50 | 38.35 | 9.03 | 1.87× |
| | 1.57 | PMQ | 59.29 | 30.27 | 8.23 | 1.97× |
| | 1.57 | PMQ+ODP | 58.84 | 30.27 | 7.13 | 2.06× |

Derived from Table 4 [Mine]:

| Model | Bits | Size vs 16-bit | Reduction | Implied bits per weight (16 × ratio) | ODP: Act Params | ODP: LM-Eval | ODP: speed |
|---|---|---|---|---|---|---|---|
| 8×7b | 2.54 | 16.78% | 83.22% (5.96×) | 2.68 | −12.6% | −0.56 | ×1.049 |
| 8×7b | 2.05 | 13.85% | 86.15% (7.22×) | 2.22 | −13.4% | −0.57 | ×1.078 |
| 8×7b | 1.57 | 11.18% | 88.82% (8.95×) | 1.79 | −13.3% | −0.72 | ×1.038 |
| 8×22b | 2.54 | 16.56% | 83.44% (6.04×) | 2.65 | −13.4% | −0.87 | ×1.028 |
| 8×22b | 2.05 | 13.64% | 86.36% (7.33×) | 2.18 | −13.3% | −1.44 | ×1.039 |
| 8×22b | 1.57 | 10.76% | 89.24% (9.29×) | 1.72 | −13.4% | −0.45 | ×1.046 |

- Stored size implies 0.11 to 0.22 bits per weight more than the nominal label. Uniform 2.00 implies 2.25 (8×7b) and 2.17 (8×22b).
- Dense comparison: PMQ+ODP at 2.54 bits (16.24 GB, 66.94) is 1.75 points above 16-bit LLaMA2-13b (26.03 GB, 65.19); at 2.05 bits (13.41 GB, 62.68) it is 1.16 above LLaMA2-7b (13.48 GB, 61.52); at 1.57 bits (53.77) it is below both.
- The uniform 2-bit model is faster (1.72×) than PMQ at 2.05 bits (1.67×) at nearly the same size.

### Table 8 (p.17): PMQ allocation with a different base quantizer

| Base quantizer | Bits | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | MMLU | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| GPTQ | 2.54 | 80.52 | 77.10 | 51.28 | 82.54 | 79.03 | 73.95 | 39.18 | 56.37 | 67.50 |
| GPTQ | 2.05 | 79.16 | 73.06 | 48.38 | 80.58 | 74.95 | 71.27 | 31.79 | 46.80 | 63.25 |
| GPTQ | 1.57 | 72.42 | 62.46 | 37.88 | 73.55 | 63.17 | 66.38 | 26.80 | 32.25 | 54.49 |
| OmniQuant | 2.54 | 81.63 | 78.66 | 52.91 | 82.54 | 80.17 | 74.51 | 39.20 | 59.83 | 68.80 |
| OmniQuant | 2.05 | 79.77 | 74.24 | 48.65 | 81.09 | 75.76 | 72.48 | 33.01 | 47.15 | 64.01 |
| OmniQuant | 1.57 | 73.33 | 65.28 | 38.54 | 74.06 | 66.61 | 66.59 | 26.74 | 35.20 | 55.79 |

OmniQuant here means learnable weight clipping on 256 C4 sequences, about 480 minutes against 90 for GPTQ (p.17). [Mine] Printed gains +1.30, +0.76, +1.30. The comparison is not budget-matched (256 against 128 sequences, 5.3× the time). OmniQuant does not win every cell: BoolQ ties at 2.54 bits and MathQA is lower at 1.57 (26.74 against 26.80). The 2.54-bit OmniQuant average is printed 68.80; the cells average 68.68.

### Table 9 (p.18): harder benchmarks

| Method | Bits | GSM8K | HumanEval pass@10 | NIAH |
|---|---|---|---|---|
| 16-bit | 16.00 | 58.30 | 59.15 | 100.00 |
| Uniform | 3.00 | 38.13 | 29.88 | 98.48 |
| Uniform | 2.00 | 0.00 | 0.00 | 0.00 |
| BSP | 2.54 | 4.25 | 3.21 | 42.21 |
| Hessian | 2.54 | 33.59 | 25.49 | 100.00 |
| Hessian | 2.05 | 17.24 | 7.84 | 93.45 |
| PMQ | 2.54 | 37.67 | 29.34 | 100.00 |
| PMQ+ODP | 2.54 | 35.25 | 27.58 | 100.00 |
| PMQ | 2.05 | 19.97 | 11.83 | 100.00 |
| PMQ+ODP | 2.05 | 18.04 | 10.02 | 99.26 |

[Mine] Share of the 16-bit score kept: PMQ 2.54 keeps 64.6% of GSM8K and 49.6% of HumanEval; PMQ 2.05 keeps 34.3% and 20.0%; uniform 3-bit keeps 65.4% and 50.5% and is ahead of PMQ 2.54 on both. ODP costs a further 2.42 and 1.76 points at 2.54 bits and 1.93 and 1.81 at 2.05. The uniform 3-bit panel of Fig. 9 has two red cells and one yellow cell (page render, confirmed by pixel counts on the embedded image); if red is 0 and yellow 0.5 on the colour bar, the grid mean is 162.5/165 = 98.48, exactly the printed value, so the NIAH column is very likely the mean over the 15 × 11 grid. Fig. 9 also has a 1.57-bit panel (two non-green cells, visual) for which Table 9 has no row.

### Tables 13 and 14 (pp.19-20): latency and deployment

Table 13, seconds per generated token for [batch, input length]:

| | Hardware | [1,512] | [1,1024] | [1,2048] | [1,4096] | [8,2048] | [8,4096] | [16,2048] | [16,4096] |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 2×A100 | 0.029 | 0.038 | 0.043 | 0.057 | 0.009 | 0.011 | 0.007 | 0.010 |
| MC 2.54-bit | 1×A100 | 0.015 | 0.018 | 0.019 | 0.025 | 0.004 | 0.005 | 0.004 | 0.004 |
| Speedup (%) | | 48.3 | 52.7 | 56.2 | 56.1 | 55.4 | 54.3 | 47.6 | 60.1 |

[Mine] The last row is the latency reduction $1-t_{MC}/t_{FP}$; from the printed latencies I get 48.3, 52.6, 55.8, 56.1, 55.6, 54.5, 42.9, 60.0, i.e. 1.75× to 2.50× in throughput.

Table 14:

| Model | Hardware | Loading memory | Peak GPU memory | LM-Eval % | Token/s |
|---|---|---|---|---|---|
| Mixtral 8×7b | 2×A100 | 96.8 GB | 112.6 GB | 71.29 | 23 |
| Mixtral 8×7b | 1×3090 | OOM | OOM | - | - |
| LLaMA2-13b | 1×A100 | 26.0 GB | 33.4 GB | 65.19 | 46 |
| LLaMA2-13b | 1×3090 | OOM | OOM | - | - |
| Mixtral 8×7b, MC 2.54-bit | 1×A100 | 16.2 GB | 20.7 GB | 66.94 | 38 |
| Mixtral 8×7b, MC 2.54-bit | 1×3090 | 16.2 GB | 20.7 GB | 66.90 | 52 |

[Mine] On the A100 the 16-bit dense LLaMA2-13b is faster than MC (46 against 38 token/s). MC is 1.65× the 16-bit Mixtral on A100 (38/23). The 3090 is faster than the A100 for the same compressed model (52 against 38), with no explanation. Batch size and sequence length for Table 14 are not given.

### Figure 1 (p.2)

- Panel (a): MMLU five-shot against activated parameter size in billions, counting 16 bits as one parameter. Printed point labels: MC on 8×7b 2.0b, 1.6b, 1.3b; MC on 8×22b 5.5b, 4.5b, 3.6b; uniform 2-bit 1.9b and 5.2b. [Mine] These equal Table 4's activated sizes with ODP divided by 2 GB per billion (3.96, 3.23, 2.55 and 10.96, 9.03, 7.13 GB) and 3.70 and 10.35 GB for uniform. No accuracy is printed in the panel. The claim on p.3 that the 2.54-bit model beats 16-bit LLaMA2-13b by about 8% on MMLU five-shot can only be half checked: Table 3 has 61.19 for PMQ at 2.54 bits; the LLaMA2-13b value is printed nowhere.
- Panel (b): total and activated size in GB for LLaMA3-8b, LLaMA2-13b, DeepSeek-16b, Mixtral 8×7b and Mixtral 8×7b at 2.05 bits, with lines for an 80 GB A100 and a 24 GB 3090. Printed axis ticks 87.1, 29.8, 24.2, 3.7 and ratio marks ×3.6 and ×8. [Mine] 87.1/24.2 = 3.60 and 29.8/3.7 = 8.05, so the ticks pair as Mixtral total and activated, and DeepSeek-16b total and activated; the bars are not labelled individually.

## Ablations and sensitivity

- **Allocation criterion (Figs. 5-6, p.8).** Curves over the nine budgets for random allocation, activated weight alone, activated frequency alone, Hessian, Frobenius norm alone and PMQ, plus a 16-bit line and the uniform 2-bit point; y is WikiText2 perplexity (log axis in Fig. 5, linear 5 to 25 in Fig. 6). The paper's reading (p.8): random is far worse; routing score alone is better than random but still poor; frequency alone beats weight alone; Frobenius norm and PMQ beat Hessian; Frobenius norm matches PMQ above 2 bits and PMQ pulls ahead below. Only the Hessian and PMQ values are printed (Table 7). [Mine, visual] The order at every budget is weight (worst), frequency, Hessian, Frobenius, PMQ (best); the uniform 2-bit point lies between the weight-only and frequency-only curves; Frobenius and PMQ markers coincide from 1.94 bits upward. So the $\phi^{\alpha}w^{\beta}$ prefactor changes the perplexity visibly only below 2 bits, consistent with derivation (d).
- **Exponents $\alpha,\beta$ with $\gamma=2$ (Table 10, p.18)**, WikiText2 perplexity, described as Mixtral 8×7B at 2 bits:

| | $\beta=1$ | $\beta=1.5$ | $\beta=2$ |
|---|---|---|---|
| $\alpha=1$ | 5.92 | 5.92 | 5.91 |
| $\alpha=1.5$ | 5.92 | 5.91 | 5.96 |
| $\alpha=2$ | 5.91 | 5.96 | 5.95 |

  The whole grid spans 0.05 perplexity. The paper reads it as stable with a slight decline once $\alpha+\beta$ exceeds $\gamma$ (p.18). [Mine] The best value occurs at $\alpha+\beta=3$ (three cells at 5.91) and the decline only at 3.5 and above. $\gamma$ itself is never varied, and the setting used for the main tables is not stated.
- **Base quantizer (Table 8).** See Results.
- **Share of protected tokens (Fig. 7, p.9)**, 2.05-bit model: protecting 2% moves perplexity from 6.46 to 6.24 while the removed share of activated expert parameters goes from 15.1% to 14.8% (prose, p.9). Beyond 2% the perplexity stays roughly flat and the removed share falls almost linearly up to 20% protected (prose and curve shape; x-axis 0 to 0.20).
- **Masking instead of protecting (Fig. 8, p.9)**: removing all experts for the least important tokens. At 2% masked the removed share is 15.8% and perplexity 6.35 (prose); the curve then grows quickly up to 9% masked (the paper calls the growth exponential). Which configuration the masking is added to (weight-only pruning or ODP) is not stated.
- **Threshold (Table 12, p.19)**, WikiText2, 2.05-bit model:

| $\mu$ for $w_1/w_0$ | PPL | Avg. pruning params |
|---|---|---|
| 0.4 | 6.29 | 12.00% |
| 0.5 | 6.49 | 16.51% |
| 0.6 | 6.64 | 19.25% |
| 0.7 | 6.89 | 22.43% |
| Median | 6.48 | 15.18% |
| ODP (median + protection) | 6.22 | 14.88% |

  [Mine] Against PMQ alone (5.91, Table 7), weight-only pruning costs +9.6% perplexity (6.48) and ODP +5.2% (6.22). Fixed thresholds are not combined with protection, and there is no comparison at equal removed share.
- **Other token criteria (Table 11, p.19)**, 30% of tokens reduced from two experts to one by a token statistic:

| Method | $\mu$ column | Avg.CP | WikiText2 | LM-Eval % | GSM8K | HumanEval pass@10 | NIAH |
|---|---|---|---|---|---|---|---|
| Token kurtosis | 0.3 | 15.62% | 7.16 | 57.22 | 14.05 | 6.54 | 93.16 |
| Token variance | 0.3 | 15.62% | 6.69 | 60.02 | 17.33 | 7.92 | 95.37 |
| Token mean | 0.3 | 15.62% | 6.82 | 59.27 | 17.76 | 6.02 | 95.65 |
| ODP | - | 14.88% | 6.22 | 63.25 | 18.04 | 10.02 | 99.26 |

  [Mine] The removed-share quantity has three names (CR in Figs. 7-8, Avg.CP, Avg. pruning params) and no definition. Table 11 gives 15.62% when 30% of tokens lose one of two experts, about half the token share, as expected if it measures the share of activated expert parameters removed. On that reading ODP's 14.88% means roughly 29% of tokens run one expert, not the 50% a median threshold would give on its own calibration distribution. The paper does not comment.
- **Bit sweep.** Tables 2, 5, 6, 7 above.
- **Allocation maps (Fig. 10, p.21; A.5, p.17).** Nine 8 × 32 maps (expert by block), one per budget. The paper states that low budgets protect only a few positions and that positions protected at low budgets stay protected as the budget grows (p.17). [Mine] Decoded from the embedded images (Mixtral 8×7b, 32 blocks, 256 experts); compositions are (3-bit, 2-bit, 1-bit) experts per block:

| Model bits | Bits per block | Most frequent composition: blocks | Other compositions: blocks | Experts at 1 / 2 / 3 bits |
|---|---|---|---|---|
| 1.57 | 12 | (1,2,5): 32 | none | 160 / 64 / 32 |
| 1.69 | 13 | (2,1,5): 28 | (1,3,4): 4 | 156 / 40 / 60 |
| 1.81 | 14 | (2,2,4): 29 | (1,4,3): 3 | 125 / 70 / 61 |
| 1.94 | 15 | (3,1,4): 28 | (1,5,2): 3; (2,3,3): 1 | 121 / 46 / 89 |
| 2.05 | 16 | (3,2,3): 28 | (2,4,2): 2; (1,6,1): 2 | 90 / 76 / 90 |
| 2.2 | 17 | (4,1,3): 28 | (3,3,2): 2; (2,5,1): 2 | 90 / 44 / 122 |
| 2.3 | 18 | (4,2,2): 29 | (3,4,1): 3 | 61 / 70 / 125 |
| 2.42 | 19 | (5,1,2): 29 | (4,3,1): 2; (3,5,0): 1 | 60 / 40 / 156 |
| 2.54 | 20 | (5,2,1): 29 | (4,4,0): 3 | 29 / 70 / 157 |

  [Mine] What the decoded maps show:
  - Every block sums to its budget in all nine panels, and only compositions from derivation (b) occur.
  - The allocation is polarized. At every budget above 12 bits, 28 or 29 of the 32 blocks take the composition with the fewest 2-bit experts the constraints permit (one when the parity of the budget allows, otherwise two). At 2.05 bits only 76 of 256 experts are 2-bit; 90 are 3-bit and 90 are binary. Even at 2.54 bits 29 experts are binary. So the lower bound on 2-bit experts is active almost everywhere, and PMQ is close to a 3-bit / 1-bit partition of the experts.
  - My interpretation: the solver trades a 2-to-3-bit gain on an important expert against a 2-to-1-bit loss on an unimportant one and nearly always prefers it, which requires the important expert's cost to be far larger. That is what the frequency-cubed scaling of derivation (d) produces.
  - Share of expert weights stored at 1 bit: 62.5%, 60.9%, 48.8%, 47.3%, 35.2%, 35.2%, 23.8%, 23.4%, 11.3% from 1.57 to 2.54 bits.
  - Nesting, the paper's claim on p.17: between neighbouring budgets 26, 31, 29, 30, 30, 27, 27, 31 of 32 blocks change by exactly one expert gaining one bit. In the remaining 25 block-steps an expert loses a bit, so the allocations are mostly but not strictly nested. All 32 experts that hold the 3-bit slot at 1.57 bits stay at 3 bits in every panel.
- **Routing statistics by dataset (Fig. 3, p.5).** Expert-drop loss, mean routing weight and activation frequency per expert and layer, on C4 and on MATH. The paper notes large differences between experts, experts with low weight but high frequency, and sparser routing on MATH. Colour-bar ticks in the embedded images: loss 0.025 to 0.125 on both datasets; weight 0.04 to 0.16 (C4) and 0.05 to 0.25 (MATH); frequency 0.04 to 0.16 (C4) and 0.050 to 0.200 (MATH). [Mine, visual] The two loss maps look alike (the second layer is darkest except one near-zero expert); the routing maps differ between datasets.
- **Not ablated**: $\gamma$; the two at-least-one constraints; the bit choice set (no 4-bit or 0-bit option); per-block against global budget; the definition of $\mathcal F$; calibration set, size or seed for the allocation; the two factors of Eq. 6 separately; ODP on the 16-bit model.

## Limitations

### Stated by the authors

- There is no limitations section.
- On GSM8K, HumanEval and long-context NIAH the loss from compression is larger than on the main benchmarks, the authors expect larger losses at ultra-low bit-widths, and they describe complex tasks as open for future work (A.4, p.17).
- OmniQuant gives better accuracy than GPTQ at about 480 against 90 minutes (A.3, p.17).
- Bit-width cannot easily be changed dynamically at inference, which is why the online stage prunes instead (p.3).
- Future work named: multimodal models and hardware-specific optimisation (p.10).

### Mine

1. **One architecture.** Only Mixtral: 8 experts, top-2, no shared experts. Eq. 5 is written for $k=2$. Nothing on fine-grained MoE models with tens of experts per layer.
2. **No seeds or variance.** Calibration sequences are random with no seed. Single-task swings of 5 to 6 points between neighbouring bit-widths (BoolQ) show the noise level; the 0.05 spread of Table 10 and the 0.3 to 1.5 point gaps between PMQ and Hessian at 2.20 bits and above are not distinguishable from it.
3. **The headline average is not reproducible from the printed cells.** With the recomputed 16-bit mean (72.04) the loss at 2.54 bits is 4.54 points, not 3.79. No ranking changes.
4. **Baselines are weak or unmatched.**
   - Uniform 2-bit GPTQ collapses here (perplexity 16.38). `AlphaQ.md` records a uniform 2-bit Mixtral with the same 13.61 GB footprint at perplexity 6.30, so part of the 20-point gap is baseline strength. Whether the uniform runs keep attention and the router at 4 bits is not stated; the labels 2.00 and 3.00, against 2.05 for a 2.0-bit expert average with 4-bit attention, suggest they do not, in which case the comparison also changes router precision.
   - No uniform baseline at a matched size between 2 and 3 bits, and no PMQ result at 3 bits or above. Uniform 3-bit beats PMQ 2.54 on the eight-task average, GSM8K and HumanEval for 18% more bits.
   - BSP was re-run by the authors with an unstated base quantizer; the Hessian baseline is not specified.
   - The dense comparison uses only 16-bit LLaMA2 models. A quantized dense model of equal memory is the relevant competitor (4-bit LLaMA2-13b would be about 26.03 × 4/16 = 6.5 GB) and is absent.
5. **Evaluation breadth against the headline.** The main text rests on multiple-choice accuracy and perplexity. Generation is in the appendix and loses a third to a half of the 16-bit score at 2.54 bits and two thirds to four fifths at 2.05 (Table 9). All ablations are perplexity-only.
6. **Hyperparameters judged on the reported test metric.** $\alpha,\beta$ (Table 10), the protected share (Fig. 7) and the threshold (Table 12) are all assessed on WikiText2 test perplexity. Calibration (C4) and evaluation data are otherwise disjoint.
7. **Calibration dependence untested.** The allocation uses C4 only, while Fig. 3 itself shows routing changes on MATH. Experts that are rare on C4 tend to get 1 bit (derivation (d)) and also see the fewest GPTQ calibration tokens.
8. **Unreported overhead.** The cost of the Eq. 3 probes; the cost of obtaining attention probabilities and a top-2% selection in every block; batching with a variable number of experts per token. ODP's own latency effect is visible only in Table 4 (×1.03 to ×1.08); Tables 13 and 14 report PMQ+ODP together.
9. **Speedups are confounded by GPU count.** The 16-bit baseline runs across two or four GPUs, the compressed model on one (Table 4 caption, Table 13).
10. **Claims the tables do not support.** See items 1, 3, 4, 11, 14 and 19 of the next list, and the closing claim of A.9 that in the 3090 setting the compressed MoE beats the dense model in memory, accuracy and speed (p.20). On the 3090 the dense model does not run at all, so the speed comparison is 52 token/s on the 3090 against the dense model's 46 token/s on an A100; on the same A100 the dense model is faster (46 against 38).
11. **ODP during generation is undefined.** Eq. 6 needs attention from later tokens. The paper does not say how the newest token is scored in cached decoding, although Table 13 reports per-token generation latency.
12. **The cost function is a heuristic product.** It is not derived from a loss model, it counts routing statistics three times (derivation (d)), it assumes experts contribute additively (one-at-a-time probes) and it ignores routing changes caused by quantization (the router is quantized too). Its visible effect is a polarized allocation in which the 2-bit level is used as little as the constraints permit (decoded Fig. 10, under Ablations); the paper does not report or discuss this.
13. **Attention decay is shown on one head for one sequence** (Fig. 4). No aggregate measurement supports the mechanism.

### Internal inconsistencies [Mine]

1. Size reduction at 2.54 bits: 76.6% in the abstract (p.1); 84% in A.1 (p.15); Table 4 gives 96.80 to 16.24 GB, 83.2%.
2. The allocation is called a Linear Program (abstract, p.2) and an Integer Program (pp.5-6).
3. ODP accuracy cost: below 0.6% (abstract), below 1% (p.10); Table 4 has 0.56, 0.57, 0.72 for 8×7b and 0.87, 1.44, 0.45 for 8×22b.
4. ODP saving: 15% (abstract, p.7, p.10); Table 4's activated sizes fall 12.6 to 13.4%; Table 12 has 15.18% and 14.88%; the prose on p.9 has 15.1% and 14.8%.
5. Perplexity of weight-only pruning and ODP at 2.05 bits: 6.46 and 6.24 in the prose (p.9); 6.48 and 6.22 in Table 12; 6.22 in Table 11.
6. Table 11's ODP row lists LM-Eval 63.25, the PMQ-only value; Table 4 gives 62.68 for PMQ+ODP at 2.05 bits. The other cells of that row match Table 9's PMQ+ODP row.
7. Prose on p.10 gives 16.65 GB total and 3.69 GB activated for the 2.54-bit model; Table 4 gives 16.24 and 3.96.
8. Tables 2 and 5, printed average against mean of the eight cells: 16-bit 71.29 / 72.04; Uni 2.00 42.67 / 43.20; BSP 49.07 / 48.67; Hessian 2.54 67.18 / 66.43; Hessian 2.42 64.23 / 64.63; Hessian 1.69 51.39 / 51.52; PMQ 2.30 64.91 / 65.16; PMQ 2.20 63.29 / 63.32; PMQ 1.57 54.49 / 54.36. The other 13 rows agree to about 0.01. Two have a simple possible cause: the 16-bit gap equals a 6.0-point error in a single cell, and PMQ 2.30 would match if PIQA were 81.11 instead of the non-monotone 83.11. Which side is wrong cannot be told from the PDF. With recomputed means PMQ leads Hessian by 1.07 at 2.54 bits (printed 0.32).
9. Table 6's loss subscripts do not match its own 16-bit row or Table 3 (see Results).
10. Table 7 labels two Hessian rows 1.05 and 1.97 where every other table has 2.05 and 1.94.
11. The main text (p.9) says Hessian trails by 0.2 at 2.54 bits and by 9.4 at 1.57; Table 2 gives 0.32 and 8.58; A.1 (p.15) says 0.3 to 8.6.
12. A.1 gives a 4.5-point gain of PMQ at 1.69 bits (38.35) over uniform 2-bit (34.05) on MMLU five-shot; the difference is 4.30.
13. Fig. 1(b) shows 87.1 and 24.2 GB for Mixtral 8×7b (my pairing of the axis ticks; ratio mark ×3.6); Table 4 has 96.80 and 26.31 GB (ratio 3.68).
14. The 4-bit non-expert weights are said to add at most 0.05 bits (p.6); the labels imply 0.073 at 1.57 and 0.058 at 2.05 bits (derivation (c)).
15. In Table 4 the uniform 2.00-bit 8×7b model (13.61 GB) is larger than the 2.05-bit PMQ model (13.41 GB); for 8×22b the order is reversed (38.08 against 38.35).
16. Speed of the 2.54-bit model: 1.71× (Table 4), 38/23 = 1.65× (Table 14), 1.75× to 2.50× from Table 13; the prose says 40% to 60% (pp.19-20) where Table 13 prints 47.6 to 60.1. For [16,2048] Table 13 prints 47.6 where the printed latencies give 42.9.
17. A.9 treats 15% as the share of tokens that lose an expert and points to Table 12, whose column is a parameter share; Table 11 pairs a 30% token share with 15.62%.
18. Table 10's caption names the model Mixtral 7×8B; its reading of the grid does not match the grid (see Ablations).
19. A.3 says OmniQuant beats GPTQ on all eight benchmarks; BoolQ ties and one MathQA cell is lower.
20. Notation slips: the integer range $[0,\dots,2^{B}]$ (p.4); the direction of the assignment in Eq. 5; the index and the denominator in Eq. 6; the index order in Eq. 10; p.9 says the protection covers 2% of the experts where tokens are meant.
21. Positions in the Fig. 3 discussion mix conventions: the near-zero expert is cited as [2, 4] and its layer as layer 2, while it sits at column index 1 of the embedded map, the same column as the expert cited as [1, 3] (p.5; visual).
22. Table 14 lists LM-Eval 66.94 on the A100 and 66.90 on the 3090 for the same model.
23. The LM Harness citation carries the year 2013 (p.7, p.12).
24. Table 2's caption defines Uni as 2-bit while the table also has a 3.00 row.

## Relation to other work in this project

- **`GPTQ.md`** is the base quantizer. That note records that GPTQ's own 2-bit results exist only with grouping and only at 175B scale, so uniform 2-bit GPTQ on 7b-size experts is outside the regime GPTQ itself reported; its collapse here is not surprising and makes it a soft baseline.
- **`OmniQuant.md`**: the note records 40 epochs for W2A16 and that it had not converged. MC-MoE's Table 8 uses only OmniQuant's learnable clipping with 256 sequences and shows the allocation carries over to another quantizer at 5.3× the time.
- **`SliMLLM.md`** (same first author): mixed precision inside a dense layer at the level of 128-column groups, pairing N+1 with N−1 bits. MC-MoE moves the unit to a whole expert and replaces the pairing rule by a small integer program. The two are not combined here.
- **`BiLLM.md`** (same first author): structured binarization at about 1.1 bits with special treatment of salient columns. MC-MoE's 1-bit experts are plain sign plus one scale per matrix as far as A.2 says, so the 62.5% of expert weights that are binary at 1.57 bits use the plainest binarizer.
- **`AMQ.md`, `BAQ.md`**: other allocation formulations. AMQ searches per-layer 2/3/4 bits under a memory budget; BAQ derives a closed-form allocation from a distortion model $c\,2^{-2R}$. MC-MoE measures the three error values per expert directly and multiplies them by routing statistics; it has no distortion model and no cross-block budget.
- **`MoEQuant.md`**: MoE PTQ at 3 and 4 bits, uniform, with balanced self-generated calibration and a gate-weighted Hessian. Complementary: MC-MoE uses routing statistics only to choose bit-widths and then runs unweighted GPTQ. The philosophies differ on rare experts: MoEQuant gives them more calibration signal, PMQ gives them fewer bits. Both notes report Mixtral 8×7b 16-bit WikiText2 perplexity 3.84. Their generation numbers are not comparable (16-bit GSM8K 65.88 there against 58.30 here), but both find generation falling much faster than perplexity.
- **`EAQuant.md`**: weight-and-activation PTQ for MoE with explicit router calibration. That note records EAQuant citing MC-MoE as weight-only prior work and reusing rows of this paper's Table 7 as baselines. MC-MoE keeps the router at 4 bits and never measures routing changes, the failure mode EAQuant targets.
- **`AlphaQ.md`**: uses PMQ as its main baseline. Relevant points recorded there: PMQ's allocation and accuracy change with the calibration set (Mixtral at 2.5 bits calibrated on C4 / MATH / GitHub-Code: MMLU 55.8 / 47.4 / 45.0, HumanEval 29.3 / 13.7 / 25.1, GSM8K 37.7 / 41.0 / 29.6); its uniform 2-bit baseline is far stronger than this paper's (6.30 against 16.38 perplexity at 13.61 GB); in its runs PMQ falls below uniform on Mixtral at 3.5 bits; several of its PMQ and Hessian cells for Mixtral differ from this paper's Table 2. This note adds that the source's own average column is not always the mean of its cells, so comparisons should use per-task cells.
- **`KVSink.md`, `IntactKV.md`**: both rest on a few tokens dominating attention. IntactKV protects the KV of pivot tokens in a weight-quantized model; ODP protects their expert computation. KVSink argues that finding such tokens from attention scores is impractical (dynamic overhead, fused kernels do not expose scores), which is exactly what Eq. 6 requires.
- **`AWQ.md`**: its Table 5 reports Mixtral-8x7B 16-bit perplexity 5.94, against 3.84 here. The protocols differ, so perplexities must not be compared across the two papers.

What this paper adds: expert-level mixed precision below 3 bits for MoE models, evidence that a directly measured output error is a better allocation signal than a Hessian score at this granularity, and a token-protection rule for dynamic expert skipping. What it contradicts or leaves in tension: KVSink's practicality argument, and the later re-evaluation in AlphaQ of both the uniform baseline and the calibration robustness of PMQ.

## Open questions and research hooks

1. **Is the significance prefactor needed?** Run $\alpha=\beta=0$ (Frobenius only) against the default with at least three calibration seeds and per-task cells. Fig. 6 suggests no difference above 2 bits.
2. **Remove the triple counting.** Replace $\epsilon_{i,j}$ by the per-token expert error $d_{i,j}$ and use the cost implied by the layer loss, $n_i\,\overline{w_i^2}\,d_{i,j}^2$, with no extra exponents. Compare with an end-to-end proxy such as the KL divergence of the logits.
3. **Global budget.** One knapsack over all 256 experts (768 binary variables) instead of 32 independent ones. Does it move bits into the second layer, which Fig. 3 marks as most sensitive, and does it help at 1.57 bits where every block is forced to (1,2,5)?
4. **Wider choice set.** Add 4 bits and expert removal (0 bits). Is there any mixed allocation at an average of 3.0 that beats uniform 3-bit at equal size?
5. **Why does uniform 2-bit collapse while a mix with five binary experts per block does not?** Test uniform 2-bit experts with 4-bit attention and router; uniform 2-bit plus one 3-bit expert per block; and a stronger 2-bit quantizer. This separates allocation from router precision and baseline strength.
6. **Calibration robustness.** Recompute the allocation on MATH and on code; report the overlap of the 3-bit sets and the downstream change, with error bars.
7. **Combine with MoE-aware calibration.** Gate-weighted Hessian and expert-balanced data inside the GPTQ step, especially for the experts that receive 1 bit.
8. **Routing shift.** Measure how often the top-2 set changes after PMQ and how the distribution of $w_1/w_0$ moves. This would explain why a median threshold prunes about 29% of tokens rather than half, and whether $\mu$ should be calibrated on the quantized model.
9. **A causal importance score.** Replace Eq. 6 by something available at decode time (attention received so far, or a detector that needs no attention map) and measure generation quality and latency with a KV cache.
10. **Better binary experts.** Swap sign-plus-scale for a structured binarizer in the 1-bit experts at the same budget.
11. **Are the two at-least-one constraints useful, and is the 2-bit level needed at all?** The 2-bit lower bound is active in 28 or 29 of 32 blocks at every budget above 12 bits (decoded Fig. 10). Test a pure 3-bit / 1-bit split (four and four experts at 2.05 bits) and, in the other direction, a cost that makes the solver use more 2-bit experts.
12. **Matched dense comparison.** Compare against 3-bit and 4-bit dense models of equal memory on GSM8K and HumanEval, not only on the multiple-choice average.

## Reproducibility

- **Code**: URL on p.1; not opened.
- **Given**: calibration set and size for the allocation (C4, 128 × 2048 tokens, p.7); bit choices 1, 2, 3; per-block budgets 12 to 20 bits for 8 experts (Fig. 10); 4 bits for non-expert weights; $\gamma=2$ in the exponent ablation (p.18); 2% protected tokens; per-layer median threshold; OmniQuant variant with 256 C4 sequences; HQQ storage.
- **Not given**: the $\alpha,\beta,\gamma$ used for the main tables (three settings tie in Table 10); GPTQ group size, damping, block size and grid type; how 1-bit experts pass through GPTQ; the definition of $\mathcal F$ and the quantizer used in the Eq. 3 probes; the Hessian baseline; the solver; data and model state (16-bit or quantized) for the ODP threshold; head aggregation and tensor in Eq. 6; the scope of the top-2% selection; harness version, prompts, few-shot details, perplexity context length, HumanEval sampling, NIAH protocol; batch settings of Tables 4 and 14; seeds.
- **Runtime and hardware**: GPTQ about 90 minutes for Mixtral 8×7b on two A100-80GB; OmniQuant about 480 minutes; allocation about a second; four A100-80GB for 8×22b with no time given (p.4, p.6, p.7, p.17). Deployment: 16.2 GB to load and 20.7 GB peak for the 2.54-bit model (Table 14).
