# MC#: Mixture Compressor for Mixture-of-Experts Large Models

- **PDF**: `ptq/inbox/pdf/MCSharp.pdf` (15 pages; the title on p.1 is exactly the one above and matches the paper named in the task and the filename)
- **Authors (p.1)**: Wei Huang, Yue Liao, Yukang Chen, Jianhui Liu, Haoru Tan, Si Liu, Shiming Zhang, Shuicheng Yan, Xiaojuan Qi
- **Affiliations (p.1 footnote)**: Department of Electrical and Electronic Engineering, The University of Hong Kong (Huang, Jianhui Liu, Tan, Zhang, Qi); School of Computing, National University of Singapore (Liao, Yan); NVIDIA Research, USA (Chen); Institute of Artificial Intelligence, Beihang University, Beijing, and Hangzhou Innovation Institute, Beihang University (Si Liu)
- **Venue / status (p.1)**: no venue is printed. The layout is that of an IEEE journal manuscript (Index Terms, IEEE membership grades after the author names, author biographies on pp.14-15). A p.1 footnote states that a preliminary version appeared at ICLR 2025 and cites [1], which is MC-MoE, arXiv:2410.06270 (p.13).
- **arXiv stamp (p.1 margin)**: arXiv:2510.10962v1 [cs.LG], 13 Oct 2025
- **Code**: none given. No repository URL appears anywhere in the PDF; the only URLs are inside references [50] and [51] (p.14).

## Read coverage

- 15 pages total (count confirmed against the PDF). Read in full: pp.1-13 (abstract, Secs. 1-5, acknowledgements; Eqs. 1-14; Tables 1-8; Figs. 1-13). Skimmed: references pp.13-14 (entries checked only where this note cites them) and author biographies pp.14-15 (no technical content).
- **This version has no appendix.** After the references there are only biographies.
- How: both. Prose from the page-marked text (`ptq/inbox/text/MCSharp.txt`); all five three-page chunks (`p001-003` to `p013-015`) opened as rendered PDF. Pages 1-4, 6-9, 11 and 12 were additionally rendered at 2550 px width and cropped to re-read Eqs. 2-4 and 6-14, Table 1 and Figs. 1-4, 6, 7, 9-13.
- Every cell of Tables 2 and 4-7 was typed once, checked by script against the text layer, and the averages recomputed. Mismatches are listed under Results and Limitations.
- Recovered from figures (printed values only): the data labels of Figs. 11 and 12; the activated-parameter labels of Fig. 2; the axis ticks and bar labels of Fig. 1; the numerical example and the loss label inside Fig. 3(b); the colour-bar ticks of Fig. 4.
- Not recoverable: marker and curve values of Figs. 2, 9, 10 and 13 and the cell values of the maps in Figs. 4-7. Nothing is printed there, so nothing is quoted; statements about them are marked as visual readings. Two data labels in Fig. 12 are printed with a stray suffix ("63.7.1", "62.4.0").
- Extraction caveats: the text layer prints tables one cell per line and glues the loss subscript onto the average (for example "69.092.2%↓" is 69.09 with subscript 2.2%↓); Eqs. 3, 7, 9 and 13 are flattened. All were re-read from the renders.
- Outside the PDF, labelled wherever used: (a) the local text of the conference version, `ptq/inbox/text/MC-MoE.txt` (ref. [1]), read in part and as text only: its setup paragraph and Table 1 (its p.7), Tables 2-4 (pp.8-10), Tables 6-7 (p.16), Tables 9-14 (pp.18-20) and Appendix A.6. Used for provenance checks and for numbers that this version shows only as plots. A note for that paper, `ptq/papers/MC-MoE.md`, was written in parallel and appeared while this note was being finished; it was read afterwards and agrees with every conference-version number quoted here. (b) Other notes in `ptq/papers/` for the Relation section.
- No text addressed to a reader or an agent was found in the PDF.
- Tags: **[MINE]** = my own derivation, arithmetic or judgement, not a statement of the paper. **[FROM MEMORY]** = recalled, not in the PDF.

## Core problem

MoE models route each token to a few experts, but every expert must sit in memory. The paper's examples: Mixtral 8×7b needs nearly 90 GB of GPU memory and DeepSeek-VL2-L over 50 GB (p.1, Fig. 1); in DeepSeek-VL2-L the expert parameters are about 77 times the attention parameters (p.1). The target is weight compression of the experts to an average of 1.5 to 2.5 bits, plus a reduction of the number of experts actually run per token (p.2).

What fails without the method, in the paper's own baselines:

- **Uniform low-bit GPTQ.** At 3 bits the printed average loss is 1.6 to 3.3 points (Tables 2, 4). At 2 bits it collapses: Mixtral 8×7b eight-task average 71.29 to 42.67 (Table 2); DeepSeek-VL2-S 69.04 to 39.44 and DeepSeek-VL2-T 63.30 to 1.41 on the five-benchmark average (Table 4). Uniform 2-bit Mixtral scores 0.00 on GSM8K, HumanEval and needle-in-a-haystack (Table 7).
- **Rule-based dynamic expert pruning** (drop the second of two routed experts when its gate weight is small relative to the first, Eq. 5) is defined for top-2 routing. The paper argues that such rules do not extend to DeepSeek-VL2's top-6 routing (pp.4, 5, 12). This is argued, not measured: no rule-based method is run on DeepSeek-VL2 (Table 6 uses random pruning as the comparison there).

Claimed fix, two stages (Fig. 3, p.3):

1. **PMQ, Pre-Loading Mixed-Precision Quantization** (static, training-free). Each expert gets 1, 2 or 3 bits. The assignment is an integer program per MoE block whose cost multiplies activation frequency, mean routing weight and the measured output error of quantizing that expert (Eqs. 6-7). GPTQ does the quantization. Attention, gating and shared-expert weights are set to 4 bits (p.6).
2. **OTP, Online Top-any Pruning** (dynamic, trained). A two-layer router per MoE block decides, per token, how many of the top-$k$ routed experts to keep (1 to $k$). It is trained with Gumbel-Softmax sampling, a distillation loss on the output logits and an $\ell_1$ penalty on the mask (Eqs. 10-14).

Relative to the conference version, the paper lists as new: the analysis of DeepSeek-VL2, OTP in place of the rule-based ODP, the VLM evaluation and the Pareto plots (p.3). PMQ itself is unchanged, and the Mixtral 8×7b PMQ results are identical to the conference version cell for cell (my check, under Results).

Evidence offered for the premise that experts differ in importance: heat maps of error, routing weight and frequency for Mixtral 8×7b on C4 and on MATH (Fig. 4, p.4), and radial plots comparing Mixtral 8×7b with DeepSeek-VL2-S (Fig. 5, p.5). No statistic is printed; the paper reads off that the VLM is the more imbalanced one (p.5).

## Mathematics

The paper has no theorem, lemma or proof. The formal content is Eqs. 1-14.

### Preliminaries (Sec. 3.1, pp.4-5)

MoE layer in the DeepSeek-VL2 form (Eq. 1, p.4), with $F_j$ the $j$-th selected expert, $F_s$ the shared experts and $w_j$ the routing weight from the gate $G$:

$$\mathbf{y}=\sum_{w_j\in\mathrm{Top\text{-}6}\{G(\mathbf{t}_i)\}} w_j\,F_j(\mathbf{t}_i)+F_s(\mathbf{t}_i)$$

In general a layer has $N$ experts and activates the top $k\le N$ (p.4). DeepSeek-VL2 is described as having 72 routed experts and two shared experts with top-6 routing (p.4); Table 3 gives 72 experts only for the L model (64 for S and T).

Layer-wise objective (Eq. 2, p.4):

$$\arg\min_{\mathbf{W}^{q}}\ \big\|\mathbf{W}\mathbf{X}-Q(\mathbf{W})\mathbf{X}\big\|_2^2$$

Linear quantizer (Eq. 3, p.4), as printed:

$$\hat{\mathbf{W}}_q=\mathrm{clamp}\!\left(\left\lfloor\frac{\mathbf{W}}{s}\right\rceil+z,\ 0,\ 2^{N}-1\right),\qquad s=\frac{\mathbf{W}_{\max}-\mathbf{W}_{\min}}{2^{b}-1},\qquad z=-\left\lfloor\frac{\mathbf{W}_{\min}}{s}\right\rceil$$

This is an asymmetric min-max uniform quantizer. Printed slips: the clamp bound uses $N$ where $b$ is meant ($N$ is also the expert count and the calibration size); the text gives the integer range as $[0,1,\dots,2^b]$ although its own example for $b=2$ is $[0,1,2,3]$; the text calls the scale $\Delta$ while the equation writes $s$. The dequantized weight $s(\hat{\mathbf W}_q-z)$ is not written.

Binarization for 1-bit experts (Eq. 4, p.4):

$$\hat{\mathbf{W}}_b=\mathrm{sign}(\mathbf{W}),\qquad \alpha=\frac{\|\mathbf{W}\|_{\ell_1}}{m},\qquad \mathrm{sign}(w)=\begin{cases}1 & w\ge 0\\ -1 & \text{otherwise}\end{cases}$$

The scale $\alpha$ is described as channel-wise (p.4); with $\mathbf W\in\mathbb R^{n\times m}$ that is one scale per row. The symbol $\alpha$ is reused for an importance exponent in Sec. 3.2.2.

**D1 [MINE], the scale is the least-squares one.** For fixed $B=\mathrm{sign}(W)$, $\|W-\alpha B\|_F^2$ is minimised at $\alpha=\langle W,B\rangle/\|B\|_F^2=\|W\|_{\ell_1}/(\text{number of entries})$. Per row of length $m$ this is Eq. 4; per matrix it is $\|W\|_{\ell_1}/(dm)$, the form used in Sec. 3.3. The paper prints both conventions and does not say which one the experiments use.

GPTQ is used as is, with Hessian $\mathbf H=2\mathbf X\mathbf X^{\top}$ and error compensation (p.4). Nothing else about GPTQ is restated.

Rule-based pruning for $k=2$ (Eq. 5, p.5), as printed, with $\mu$ a per-layer threshold set to the median of $w_1/w_0$ on calibration data:

$$\Big\{w_0=0,\ w_1=1,\ \ w_0,w_1\in\mathrm{Top\text{-}2}\{G(\mathbf{t})\}\ \Big|\ \frac{w_1}{w_0}<\mu\Big\}$$

[MINE] Read literally this zeroes $w_0$. The prose (only the primary expert is kept) means the smaller weight is zeroed and the kept one is set to 1, so the kept gate is renormalised.

### PMQ: importance factors, error and integer program (Sec. 3.2, pp.5-6)

Factors measured by running the original 16-bit model on an $N$-sized calibration set (pp.5-6):

$$\phi_i=\frac{n_i}{N}\ \ (\text{activation frequency}),\qquad w_i=\frac{\sum_{j=1}^{N}\sigma_j}{N}\ \ (\text{mean routing weight}),\qquad \text{importance}=\phi_i^{\alpha}\,w_i^{\beta}$$

$n_i$ is the number of activations of expert $i$ and $\sigma_j$ its routing weight in the $j$-th inference. Whether $N$ counts tokens or sequences, and whether $\sigma_j$ is zero when the expert is not selected, is not stated.

Error of quantizing one expert alone (Eq. 6, p.6), with $\mathcal F(\theta)$ the output under full-precision parameters and $\mathcal F(\theta[e_i\to Q(e_i,j)])$ the output when only expert $e_i$ is quantized to $j$ bits:

$$\epsilon_{i,j}=\big\|\mathcal{F}(\theta)-\mathcal{F}(\theta[e_i\to Q(e_i,j)])\big\|_F$$

The surrounding text speaks of the output activations of each MoE layer; the definition says model output. Which of the two is used, and which quantizer produces $Q(e_i,j)$ here (RTN or GPTQ), is not stated.

Integer program, one per MoE block with $n$ experts (Eq. 7, p.6):

$$\min_{x}\ \sum_{i=1}^{n}\sum_{j=1}^{3}\phi_i^{\alpha}\,w_i^{\beta}\,(\epsilon_{i,j}\,x_{ij})^{\gamma}\quad\text{s.t.}\quad \sum_{i=1}^{n}\sum_{j=1}^{3} j\,x_{ij}=n\,k,\quad \sum_{j=1}^{3}x_{ij}=1\ \ \forall i,\quad \sum_{i=1}^{n}x_{i3}\ge 1,\quad \sum_{i=1}^{n}x_{i2}\ge 1,\quad x_{ij}\in\{0,1\}$$

$x_{ij}=1$ means expert $i$ gets $j$ bits. $k$ is the target average bit-width of the block (called $b$ in the sentence before the equation; elsewhere $k$ is the routing top-$k$). At least one expert must get 3 bits and one 2 bits. $\gamma$ is a weighting hyper-parameter. The values of $\alpha$, $\beta$, $\gamma$ are not given anywhere in this paper. The abstract and p.2 call this a linear program, Sec. 3.2 an integer program.

**D2 [MINE], the objective is linear.** For $x\in\{0,1\}$ and $\gamma>0$, $x^{\gamma}=x$, so the objective is $\sum_{i,j}c_{ij}x_{ij}$ with $c_{ij}=\phi_i^{\alpha}w_i^{\beta}\epsilon_{i,j}^{\gamma}$. Eq. 7 is a 0-1 linear program: a multiple-choice knapsack with item weights 1, 2, 3 and an equality budget. It has $3n$ variables per block (24 for Mixtral, 192 or 216 for DeepSeek-VL2) and can be solved exactly by dynamic programming over (expert, bits used).

**D3 [MINE], counting consequences of the budget.** With $n_b$ the number of experts at $b$ bits, $n_1+n_2+n_3=n$ and $n_1+2n_2+3n_3=nk$ give

$$n_3-n_1=n\,(k-2).$$

At $k=2$ the block has as many 3-bit as 1-bit experts; at $k=1.5$, $n_1=n_3+n/2$; at $k=2.5$, $n_3=n_1+n/2$. Feasibility needs $nk$ integer and $1+3/n\le k\le 3-1/n$. For Mixtral ($n=8$) the reachable averages are multiples of $1/8$, and the nine model-average widths of Table 2 are exactly $k=1.5,1.625,\dots,2.5$ pushed through D7 (computed 1.57, 1.69, 1.81, 1.93, 2.05, 2.18, 2.30, 2.42, 2.54 with an expert share of 0.973; printed 1.57, 1.69, 1.81, 1.94, 2.05, 2.20, 2.30, 2.42, 2.54).

**D4 [MINE], structure of the optimum.** Dualising the budget with a multiplier $\mu$, each expert independently picks $b_i=\arg\min_j\,(c_{ij}+\mu j)$. When costs are convex and decreasing in $j$ ($c_{i1}-c_{i2}\ge c_{i2}-c_{i3}\ge 0$) this is a greedy rule: start every expert at 1 bit and spend the remaining $n(k-1)$ bits on the upgrade steps with the largest gains $c_{i1}-c_{i2}$ and $c_{i2}-c_{i3}$. Bits go where $\phi_i^{\alpha}w_i^{\beta}(\epsilon_{i,j}^{\gamma}-\epsilon_{i,j+1}^{\gamma})$ is largest. Two consequences. (a) An expert never activated on the calibration set has zero cost at every width, so its bit-width is an arbitrary tie. (b) Multiplying all costs of a block by a constant leaves its solution unchanged, and every block gets the same $k$, so the method cannot move bits between layers.

**D5 [MINE], what $\epsilon$ already contains.** Take $\mathcal F$ as the MoE-layer output on $T$ calibration tokens, let $S_t$ be the top-$k$ set of token $t$ and $\phi_i=n_i/T$. Quantizing only expert $i$ leaves routing unchanged and changes the output of token $t$ by $\mathbb 1[i\in S_t]\,w_i(t)\,\big(F_i(\mathbf t_t)-\hat F_i^{(j)}(\mathbf t_t)\big)$ by Eq. 1. Hence

$$\epsilon_{i,j}^2=\sum_{t:\,i\in S_t}w_i(t)^2\,\big\|F_i(\mathbf t_t)-\hat F_i^{(j)}(\mathbf t_t)\big\|^2=T\,\phi_i\ \overline{w_i^2\,e_{i,j}^2},$$

where the bar is the mean over the tokens routed to expert $i$ and $e_{i,j}$ is the expert's own output error. If $\sigma_j=0$ for tokens that do not select the expert, then $w_i=\phi_i\bar w_i$ with $\bar w_i$ the mean gate weight when selected, and

$$c_{ij}=\phi_i^{\alpha}w_i^{\beta}\epsilon_{i,j}^{\gamma}=T^{\gamma/2}\ \phi_i^{\,\alpha+\beta+\gamma/2}\ \bar w_i^{\,\beta}\ \big(\overline{w_i^2e_{i,j}^2}\big)^{\gamma/2}.$$

All three factors grow with usage. With $\gamma=2$ and $\alpha=\beta=1$ (inside the grid the conference version sweeps, see Ablations) frequency enters with exponent 3, against exponent 1 in the plain additive squared-error model $\sum_i\epsilon_{i,b_i}^2$ ($\alpha=\beta=0$, $\gamma=2$). PMQ is the output-error criterion with usage counted about three times. If $\mathcal F$ is the final model output, the same factors appear to first order, multiplied by a downstream Jacobian.

**D6 [MINE], the additivity assumption.** With all experts quantized, the layer error is $\big\|\sum_i\Delta Y_i\big\|_F^2=\sum_i\epsilon_{i,b_i}^2+\sum_{i\ne i'}\langle\Delta Y_i,\Delta Y_{i'}\rangle$. Eq. 7 keeps only per-expert terms measured one expert at a time. It ignores the cross terms between experts that are active on the same token, the drift of layer inputs caused by quantized earlier layers, and any change of routing after quantization. For $\gamma\ne2$ the sum has no error interpretation at all.

**D7 [MINE], model-average bits.** If experts hold a share $f$ of the quantized LLM weights and the rest is at 4 bits, the reported average is $\bar b=f\,k+4(1-f)$ and the overhead is $\bar b-k=(4-k)(1-f)$. Taking the three rows per model as $k=1.5,2.0,2.5$ (the range stated on p.10), the printed widths give overheads of 0.07 / 0.05 / 0.04 for Mixtral 8×7b (1.57, 2.05, 2.54), 0.09 / 0.08 / 0.07 for DeepSeek-VL2-L (1.59, 2.08, 2.57), 0.08 / 0.07 / 0.08 for S (1.58, 2.07, 2.58) and 0.13 / 0.12 / 0.09 for T (1.63, 2.12, 2.59). The paper's bound of at most 0.08 bits (p.6) holds for Mixtral and fails for T and for L at 1.59.

### 1-bit storage and dequantization (Sec. 3.3, pp.6-7)

2-bit and 3-bit experts use the linear quantizer and are stored and dequantized with the HQQ tool [50] (p.6). For 1-bit experts, with $\mathbf W\in\mathbb R^{d\times m}$ and $\mathbf B\in\{-1,+1\}^{d\times m}$ (Eq. 8, p.7):

$$\tilde{\mathbf{B}}=\frac{\mathrm{sign}(\mathbf{W})+1}{2}\in\{0,1\}^{d\times m}$$

Inference for one input $\mathbf x\in\mathbb R^{1\times d}$ (Eq. 9, p.7), with $s=\|\mathbf W\|_{\ell_1}/(d\times m)$:

$$s\cdot\mathbf{x}\mathbf{B}=s\Big(\sum_{j:\,\tilde{\mathbf{B}}_{ij}=1}\mathbf{x}_j-\sum_{j:\,\tilde{\mathbf{B}}_{ij}=0}\mathbf{x}_j\Big),\qquad i=1,2,\dots,m$$

Cost claim (p.7): a dense product needs $dm$ multiplications and $(d-1)m$ additions, stated as $O(m^2)$; the binary product needs $m$ multiplications and $(d-1)m$ additions, stated as $O(m)$.

**D8 [MINE].** Since $\mathbf B=2\tilde{\mathbf B}-1$, $(\mathbf x\mathbf B)_i=2\sum_{j:\tilde B_{ji}=1}x_j-\sum_j x_j$: one masked sum per output plus one shared total. The additions remain $\Theta(dm)$; only the multiplications fall from $dm$ to $m$, and the $O(m^2)$ versus $O(m)$ statement counts multiplications with $d\approx m$. No kernel is described, and Table 5 shows no speed benefit: PMQ with 1-bit experts is not faster than uniform 2-bit.

Printed slips: the index should be $\tilde{\mathbf B}_{ji}$ for $\mathbf W\in\mathbb R^{d\times m}$; the sentence introducing the binarization formula (p.6) is followed by no formula; the text refers to Eq. (12) where Eq. 9 is meant (p.7); the scale is per matrix here and per row in Eq. 4.

### OTP: candidate masks, relaxation and loss (Sec. 3.4, pp.7-8)

Candidate set for DeepSeek-VL2, $k=6$ (Eq. 10, p.7):

$$C_k=\Big\{M\in\mathbb{B}^{1\times k}\ \Big|\ 1\le\sum M\le 6\Big\}=\{\hat M_0,\dots,\hat M_5\}=\{[1,1,1,1,1,1],[1,1,1,1,1,0],[1,1,1,1,0,0],[1,1,1,0,0,0],[1,1,0,0,0,0],[1,0,0,0,0,0]\}$$

The top-$k$ experts are first ranked by gate weight; a 0 marks a pruned expert (p.7).

Objective for the mask of token $i$ in MoE layer $j$ (Eq. 11, p.7), with $G(\mathbf t_i)_k$ the top-$k$ output of the original gate, $\odot$ element-wise and $\mathcal L_D$ a distillation loss on the final output logits against the non-masked model:

$$\arg\min_{M_{i,j}\in C_k}\ \mathcal{L}_D\big(\mathbf{X};\ \{G(\mathbf{t}_i)_k\odot M_{i,j}\}\big)$$

Gumbel-max sampling of a one-hot index from a categorical $p$ (Eq. 12, p.7):

$$y=\mathrm{onehot}\big(\arg\max_i\,[\log(p_i)-\log(-\log\delta_i)]\big),\qquad \delta_i\sim U(0,1)$$

Relaxation with a learnable router $\mathrm{DM}(\cdot)$ of two linear layers per MoE block, fed the token and its original gate weights $w$ (Eq. 13, p.8), as printed except that the denominator's parentheses are balanced here:

$$\hat y_i=\frac{\exp\big((\mathrm{DM}(\mathbf t_i,w)-\log(-\log\delta_i))/\tau\big)}{\sum_j\exp\big((\mathrm{DM}(\mathbf t_i,w)-\log(-\log\delta_i))/\tau\big)}$$

The soft mask is $M_i=\hat y_i\times C_k$ (p.8). Training loss (Eq. 14, p.8), with the $\ell_1$ norm taken over the masks of the training batch:

$$\mathcal{L}=\mathcal{L}_D\big(\mathbf{X};\{G(\mathbf{t}_i)_k\odot M_{i,j}\}\big)+\lambda\,\big\|\{M\}\big\|_1$$

Without the second term the router learns the all-ones mask (p.8). Fig. 3(b) (p.3) writes the loss as $L=L_{KL}(y_{L2G},Y)+\lambda\|\mathrm{Mask}\|_1^1$, so the distillation term is drawn as a KL divergence; $y_{L2G}$ and $Y$ are not defined anywhere. The same figure marks the original gating and the attention as frozen and the mask module as trainable.

**D9 [MINE], the candidate set.** The set-builder form in Eq. 10 describes $2^6-1=63$ masks; the enumerated set has 6, the prefix masks. $\hat M_c$ keeps the $k-c$ largest gates. OTP therefore only chooses a number $m\in\{1,\dots,k\}$ of experts to keep. It never reorders experts and never drops the top-1 expert. For Mixtral ($k=2$) the set is $\{[1,1],[1,0]\}$: a binary keep-or-drop decision on the second expert, the same decision the rule of Eq. 5 makes with a threshold. The sentence on the size of the candidate set (p.7) reads as setting it to itself; from Eq. 10 and Table 1 the size is $k$.

**D10 [MINE], Eq. 13 as intended.** The index $i$ is both the token and the candidate, and the denominator sums over $j$ without $j$ appearing. With router logits $\pi=\mathrm{DM}(\mathbf t,w)\in\mathbb R^{k}$ in place of $\log p$ of Eq. 12 and $g_c=-\log(-\log\delta_c)$:

$$\hat y_c=\frac{\exp\big((\pi_c+g_c)/\tau\big)}{\sum_{c'=0}^{k-1}\exp\big((\pi_{c'}+g_{c'})/\tau\big)},\qquad \hat y\to\text{one-hot as }\tau\to0.$$

The text writes the limit as $t\to0$.

**D11 [MINE], the soft mask is a cumulative distribution.** $\tilde M=\sum_c\hat y_c\hat M_c$, and position $r$ (rank by gate weight) is 1 in $\hat M_c$ exactly when $c\le k-r$, so

$$\tilde M_r=\sum_{c=0}^{k-r}\hat y_c=\Pr[\text{keep at least }r\text{ experts}],\qquad 1=\tilde M_1\ge\tilde M_2\ge\dots\ge\tilde M_k=\hat y_0.$$

The example printed in Fig. 3(b) agrees: index probabilities (0.02, 0.01, 0.93, 0.01, 0.02, 0.01) give the soft mask (1, 0.99, 0.97, 0.96, 0.03, 0.02) printed next to them, and the hard mask shown is [1,1,1,1,0,0].

**D12 [MINE], the penalty is the expected number of kept experts.** $\|\tilde M\|_1=\sum_c\hat y_c\,(k-c)$, and the pruning ratio is $1-\|\tilde M\|_1/k$ (3.97 kept in the Fig. 3(b) example). Its gradient is $\partial\|\tilde M\|_1/\partial\pi_c=\tfrac1\tau\,\hat y_c\,\big((k-c)-\|\tilde M\|_1\big)$: mass moves towards candidates that keep fewer experts than the current expectation, with strength proportional to $\lambda/\tau$. $\tau$ and the normalisation of the norm (sum or mean over tokens and layers) are not given, so $\lambda=1$ has no meaning that transfers.

**D13 [MINE], no renormalisation.** Eq. 11 multiplies the gate weights by the mask, so the gate mass of dropped experts is removed and not redistributed. Eq. 5 instead sets the surviving weight to 1. The paper does not say which convention OTP uses for Mixtral.

### Assumptions the method rests on

Stated by the paper: experts differ in importance, and frequency, routing weight and single-expert error capture it (pp.5-6); non-expert weights are small enough to fix at 4 bits (p.6); masking low-weight experts first is the right candidate family (p.7). Implicit [MINE]: additive, interaction-free errors (D6); usage statistics of the 16-bit model on C4 or M4 transfer to the quantized model and to the evaluation tasks; the same average bit-width is right for every MoE block (D4); a distillation loss on logits with a soft mask yields good hard masks at inference; top-1 is always worth running (D9).

## Algorithm

There is no algorithm box. Reconstructed from Secs. 3.2-3.4, 4.1 and Figs. 3 and 8; "?" marks what the paper does not state.

```
# Stage 1: PMQ, training-free (Sec. 3.2, pp.5-6)
inputs : 16-bit MoE model; calibration set (C4, 128 sequences x 2048 tokens; M4 for VLM statistics);
         block-average expert bits k in [1.5, 2.5]; exponents alpha, beta, gamma (values: ?)
run the 16-bit model on the calibration set; per MoE block and expert i record
    phi_i = n_i / N                      # activation frequency
    w_i   = (1/N) * sum_j sigma_j        # mean routing weight
for each MoE block, expert i, bit-width j in {1,2,3}:
    eps[i][j] = || F(theta) - F(theta with only expert i quantized to j bits) ||_F     # Eq. 6; quantizer and output level: ?
for each MoE block:
    solve Eq. 7 (0-1 program, 3n variables) -> bits b_i in {1,2,3}, sum_i b_i = n*k,
                                               at least one expert at 3 bits and one at 2 bits
quantize with GPTQ: expert i at b_i bits (1 bit = sign and l1 scale, Eq. 4);
                    attention, gating module and shared experts at 4 bits (p.6)
store 2/3/4-bit weights with HQQ; store 1-bit weights as (sign+1)/2 plus the scale (Eq. 8)

# Stage 2: OTP, trains only a small router; everything else frozen (Sec. 3.4, pp.7-8; Fig. 3b)
per MoE block add DM = FC1, FC2 (Table 1)
for each training batch (4096 samples in total; C4 for LLMs, M4 for VLMs):
    for each token t and MoE block:
        w      = top-k gate weights from the original gate, sorted in descending order
        pi     = DM(t, w)                                  # k logits, one per prefix mask
        y_hat  = softmax((pi + g) / tau),  g ~ Gumbel(0,1) # Eq. 13; tau schedule: ?
        M_soft = y_hat @ C_k                               # Eq. 10 candidates
        gates  = w * M_soft                                # Eq. 11
    L = L_D(logits with masks, logits without masks) + lambda * ||M||_1   # Eq. 14, lambda = 1 (p.12)
inference: hard mask (tau -> 0); experts with mask 0 are skipped; shared experts always run (Fig. 8)
           # sampling or argmax at inference: ?   optimizer, learning rate, steps, batch size: ?
```

Table 1 (p.8), router configuration:

| Group | Model | FC1 | FC2 | Mask |
|---|---|---|---|---|
| LLMs | Mixtral 8 × 7b | 4096×2 | 4×2 | 2×2 |
| LLMs | Mixtral 8 × 22b | 6144×2 | 4×2 | 2×2 |
| VLMs | DeepSeek-VL2-L | 2569×6 | 12×6 | 6×6 |
| VLMs | DeepSeek-VL2-S | 2048×6 | 12×6 | 6×6 |
| VLMs | DeepSeek-VL2-T | 1792×6 | 12×6 | 6×6 |

[MINE] Reading of the shapes: FC1 maps the hidden state ($H$) to $k$ values; FC2 has $2k$ inputs, which fits the $k$ outputs of FC1 concatenated with the $k$ gate weights, and $k$ outputs; "Mask" is the $k\times k$ candidate matrix of Eq. 10. No activation function is mentioned. Weights only, the router has $Hk+2k^2$ parameters per block: 8,200 (262,400 over 32 blocks) for Mixtral 8×7b, 12,296 (688,576) for 8×22b, 15,486 (464,580) for DeepSeek-VL2-L, 12,360 (321,360) for S, 10,824 (119,064) for T. That is under 0.004% of the Param. column of Table 3 in every case, in line with the paper's description of the overhead as negligible (p.8).

Cost, as far as given:

- The integer program is solved within one second (p.6).
- GPTQ quantizes DeepSeek-VL2-L within 30 minutes (p.4).
- Compression hardware: two A100-80GB for Mixtral 8×7b, four for 8×22b, one for every DeepSeek-VL2 model (p.8).
- Not reported: the cost of computing $\epsilon_{i,j}$ ([MINE] three quantize-and-forward evaluations per expert: 768 for Mixtral 8×7b, 1,344 for 8×22b, 6,480 for DeepSeek-VL2-L, 4,992 for S, 2,112 for T); OTP training time, memory and number of steps (the step axis of Fig. 13 is labelled up to 1401); the inference cost of the router.
- Memory and speed after compression: Tables 5 and 8 under Results.

## Experimental setup

- **Models (p.8, Table 3)**: Mixtral 8×7b and 8×22b; DeepSeek-VL2-L, -S, -T. Table 3 (p.9), parameter counts with 16 bits as one parameter, LLM part only:

| Group | Model | Param. | Act Param. | B | H | E |
|---|---|---|---|---|---|---|
| LLMs | Mixtral 8 × 7b | 49b | 13b | 32 | 4096 | 8 |
| LLMs | Mixtral 8 × 22b | 141b | 39b | 56 | 6144 | 8 |
| VLMs | DeepSeek-VL2-L | 27B | 4.1B | 30 | 2569 | 72 |
| VLMs | DeepSeek-VL2-S | 16B | 2.4B | 26 | 2048 | 64 |
| VLMs | DeepSeek-VL2-T | 3B | 0.6B | 11 | 1792 | 64 |

  B = decoder blocks, H = hidden dimension, E = experts. The hidden size 2569 is printed in Tables 1 and 3; [FROM MEMORY] DeepSeek-VL2 (large) uses 2560.
- **Bit widths**: experts at 1, 2 or 3 bits with block average between 1.5 and 2.5 (p.10); attention, gating module and shared experts at 4 bits (pp.6, 8). Reported widths are averages over the language backbone (p.10): 1.57 to 2.54 for Mixtral 8×7b, 1.58 to 2.59 for the VLMs. Uniform baselines at 2 and 3 bits.
- **Tensors quantized**: weights only. Activations and the KV cache are never mentioned; the reference model is called 16-bit. The gating (router) weights are quantized to 4 bits with no ablation. Whether the vision encoder and projector of DeepSeek-VL2 are quantized is not stated; Table 3 counts LLM parameters only and Fig. 8 draws the encoders outside the quantized block.
- **Granularity**: one bit-width per expert. Inside a matrix the grid granularity (per channel or per group, group size) is not stated; the text mentions group-wise error for GPTQ and a channel-wise scale for the 1-bit case (p.4).
- **Calibration**: for the PMQ factors, C4, 128 randomly sampled sequences of 2048 tokens (p.8). Sec. 3.2.2 and the Fig. 5 caption say the VLM statistics come from M4, the LLaVA-NeXT-Interleave data [44] (p.5). Which data calibrates GPTQ itself for the VLMs is not stated. OTP router training: 4096 randomly sampled items, C4 for LLMs and M4 for VLMs (p.8).
- **Baselines and where their numbers come from**:
  - "Uni": uniform GPTQ at 3 and 2 bits (p.9). GPTQ settings (group size, damping, block size) are not given.
  - "Hessian [29]": expert bit allocation by a Hessian criterion in the HAWQ-V2 style (pp.8-9, 12). The implementation is not described.
  - "BSP [6]": the MoE quantization benchmark's block-level mixed precision, 25% of MoE layers at 4 bits and the rest at 2 bits for 2.54 bits; re-run by the authors from the official repository because some tasks were not reported there (Table 2 caption). Mixtral 8×7b only. The acronym is expanded in two different ways (Table 2 caption, p.10).
  - Gating weight, gating frequency and Frobenius norm alone as allocation rules (Figs. 9-10); not defined beyond their names.
  - ODP [1], the conference version's rule-based pruning, and "random" pruning (Table 6).
  - The paper presents all numbers as its own runs. My cross-check shows that the Mixtral numbers are those of the conference version (under Results).
- **Evaluation (p.8)**: WikiText2 perplexity; eight zero-shot tasks through the EleutherAI LM harness [51] (PIQA, ARC-e, ARC-c, BoolQ, HellaSwag, Winogrande, MathQA, MMLU; Table 2); GSM8K, HumanEval pass@10 and needle-in-a-haystack (Table 7); MMLU 5-shot in Figs. 2(a) and 11; six multimodal benchmarks through VLMEvalKit [52] (MMBench, MMStar, MME, MMMU, AI2D, OCRBench; Table 4), of which MME is left out of the average. Perplexity context length, few-shot settings for Table 2, sampling settings for pass@10 and the needle protocol are not given.
- **Hardware**: A100-80GB for compression and for Table 5 (16-bit Mixtral 8×7b on two GPUs, 8×22b on four, quantized models on one; Table 5 caption); in Table 8 the 16-bit rows run on A100 and the compressed rows on one RTX 3090.
- **Seeds / repeats**: none reported.

## Results

Bold face and shading of the original tables are not reproduced. The 16.00-bit rows carry no method label in the paper and are labelled 16-bit here; check marks are written as "yes". "Loss" columns are the subscripts printed next to the averages; they are absolute point differences to the 16-bit row although printed with a percent sign [MINE: checked by subtraction].

### Table 2 (p.9): Mixtral 8×7b, eight zero-shot tasks

| Method | Bits | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | MMLU | Avg. % (printed) | Loss (printed) | Mean of the 8 cells [MINE] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16-bit | 16.00 | 85.20 | 84.01 | 57.17 | 85.35 | 81.48 | 75.93 | 39.29 | 67.88 | 71.29 | | 72.04 |
| Uni | 3.00 | 82.10 | 78.58 | 55.80 | 82.94 | 79.28 | 74.19 | 39.26 | 60.58 | 69.09 | 2.2%↓ | 69.09 |
| Uni | 2.00 | 61.98 | 47.20 | 25.71 | 62.39 | 41.91 | 53.22 | 22.79 | 30.36 | 42.67 | 28.6%↓ | 43.20 |
| BSP [6] | 2.54 | 68.23 | 54.97 | 28.38 | 68.16 | 55.61 | 62.19 | 24.07 | 27.74 | 49.07 | 22.2%↓ | 48.67 |
| Hessian [29] | 2.54 | 80.21 | 76.38 | 51.20 | 81.11 | 78.05 | 72.97 | 35.27 | 56.21 | 67.18 | 4.1%↓ | 66.43 |
| Hessian [29] | 2.05 | 75.32 | 67.26 | 45.01 | 70.29 | 71.90 | 69.11 | 31.07 | 40.85 | 58.85 | 12.4%↓ | 58.85 |
| Hessian [29] | 1.57 | 65.26 | 52.12 | 21.84 | 68.21 | 52.91 | 50.32 | 24.99 | 31.58 | 45.91 | 25.4%↓ | 45.90 |
| PMQ | 2.54 | 80.52 | 77.10 | 51.28 | 82.54 | 79.03 | 73.95 | 39.18 | 56.37 | 67.50 | 3.8%↓ | 67.50 |
| PMQ | 2.42 | 80.36 | 75.76 | 50.17 | 80.00 | 78.13 | 73.09 | 34.97 | 53.22 | 65.71 | 5.6%↓ | 65.71 |
| PMQ | 2.30 | 83.11 | 73.59 | 47.78 | 80.83 | 76.48 | 73.14 | 33.84 | 52.54 | 64.91 | 6.4%↓ | 65.16 |
| PMQ | 2.20 | 79.05 | 73.70 | 47.87 | 74.56 | 76.63 | 72.77 | 34.24 | 47.73 | 63.29 | 8.0%↓ | 63.32 |
| PMQ | 2.05 | 79.16 | 73.06 | 48.38 | 80.58 | 74.95 | 71.27 | 31.79 | 46.80 | 63.25 | 8.0%↓ | 63.25 |
| PMQ | 1.94 | 76.88 | 68.48 | 45.48 | 75.23 | 72.05 | 72.61 | 31.16 | 40.93 | 60.35 | 10.9%↓ | 60.35 |
| PMQ | 1.81 | 76.93 | 66.67 | 43.60 | 75.50 | 70.50 | 69.85 | 28.68 | 40.71 | 59.06 | 12.2%↓ | 59.06 |
| PMQ | 1.69 | 75.41 | 64.14 | 40.61 | 68.96 | 67.01 | 68.03 | 28.04 | 37.14 | 56.17 | 15.1%↓ | 56.17 |
| PMQ | 1.57 | 72.42 | 62.46 | 37.88 | 73.55 | 63.17 | 66.38 | 26.80 | 32.25 | 54.49 | 16.8%↓ | 54.36 |

Reading [MINE, arithmetic on the printed cells]:

- **Seven printed averages do not equal the mean of their own row**: 16-bit (71.29 against 72.04), Uni 2.00 (42.67 against 43.20), BSP (49.07 against 48.67), Hessian 2.54 (67.18 against 66.43), PMQ 2.30 (64.91 against 65.16), PMQ 2.20 (63.29 against 63.32), PMQ 1.57 (54.49 against 54.36). All loss subscripts are computed from the printed 71.29. A 16-bit MMLU of 61.88 instead of 67.88 would reproduce 71.29, and a PIQA of 81.08 instead of 83.11 would reproduce 64.91 at 2.30 bits; I cannot tell which cells are wrong.
- PMQ minus Hessian on the printed averages: +0.32 at 2.54 bits, +4.40 at 2.05, +8.58 at 1.57. The text gives 0.2 and 9.4 (p.10). With the recomputed Hessian mean the 2.54-bit gap is +1.07.
- At 2.54 bits the PMQ advantage is carried by MathQA (+3.91); the other seven tasks differ by +0.08 to +1.43.
- PMQ at 2.54 bits is 1.59 points below uniform 3-bit GPTQ (67.50 against 69.09). It is 18.43 above BSP at the same width, and PMQ at 1.57 bits is still 5.42 above BSP at 2.54 (the text says 18.4 and 5.4, p.10).
- Scores are not monotone in bits. In 14 task cells the lower-bit row is higher than the next-higher-bit row, for example BoolQ 80.58 at 2.05 bits against 74.56 at 2.20, BoolQ 73.55 at 1.57 against 68.96 at 1.69, PIQA 83.11 at 2.30 against 80.36 at 2.42. Swings of up to 6 points on single tasks indicate the noise of single runs.
- The averages at 2.20 and 2.05 bits are 63.29 and 63.25: 0.15 bits for 0.04 points.

### Table 4 (p.10): DeepSeek-VL2-L/S/T, six multimodal benchmarks

The average covers MMBench, MMStar, MMMU, AI2D and OCRBench; MME is excluded (caption).

| Model | Method | Bits | MMBench | MMStar | MME | MMMU | AI2D | OCRBench | Avg. % (printed) | Loss (printed) | Mean of the 5 cells [MINE] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-VL2-L | 16-bit | 16.00 | 82.99 | 62.07 | 1644.93 | 54.67 | 82.32 | 81.30 | 72.67 | | 72.67 |
| | Uni | 3.00 | 82.64 | 60.47 | 1637.85 | 48.67 | 82.90 | 90.80 | 71.01 | 1.6%↓ | 73.10 |
| | Uni | 2.00 | 60.91 | 49.00 | 1480.39 | 40.22 | 68.36 | 74.50 | 58.60 | 14.1%↓ | 58.60 |
| | Hessian [29] | 2.57 | 80.71 | 60.00 | 1617.23 | 45.38 | 78.25 | 74.61 | 67.79 | 4.7%↓ | 67.79 |
| | Hessian [29] | 2.08 | 72.01 | 56.93 | 1578.29 | 42.00 | 75.37 | 69.11 | 61.58 | 11.1%↓ | 63.08 |
| | Hessian [29] | 1.59 | 65.89 | 50.12 | 1580.33 | 40.00 | 73.30 | 63.57 | 58.58 | 14.1%↓ | 58.58 |
| | PMQ | 2.57 | 82.56 | 60.00 | 1628.42 | 47.33 | 82.29 | 80.80 | 70.60 | 2.1%↓ | 70.60 |
| | PMQ | 2.08 | 79.21 | 56.93 | 1611.77 | 44.00 | 81.31 | 78.30 | 67.95 | 4.7%↓ | 67.95 |
| | PMQ | 1.59 | 74.83 | 54.30 | 1512.71 | 46.67 | 78.17 | 73.70 | 65.35 | 7.3%↓ | 65.53 |
| DeepSeek-VL2-S | 16-bit | 16.00 | 78.61 | 56.73 | 1654.30 | 47.33 | 79.05 | 83.50 | 69.04 | | 69.04 |
| | Uni | 3.00 | 78.69 | 54.00 | 1669.77 | 42.00 | 77.42 | 81.80 | 66.78 | 2.3%↓ | 66.78 |
| | Uni | 2.00 | 34.62 | 33.47 | 1247.61 | 23.33 | 48.77 | 57.00 | 39.44 | 29.6%↓ | 39.44 |
| | Hessian [29] | 2.58 | 72.88 | 52.27 | 1613.41 | 40.67 | 67.84 | 74.31 | 61.79 | 7.3%↓ | 61.59 |
| | Hessian [29] | 2.07 | 66.67 | 48.83 | 1498.27 | 36.77 | 67.53 | 72.52 | 58.46 | 10.6%↓ | 58.46 |
| | Hessian [29] | 1.58 | 57.28 | 41.05 | 1378.27 | 31.62 | 67.77 | 69.24 | 53.59 | 15.5%↓ | 53.39 |
| | PMQ | 2.58 | 74.05 | 54.33 | 1674.45 | 43.67 | 69.53 | 76.70 | 63.66 | 5.4%↓ | 63.66 |
| | PMQ | 2.07 | 69.16 | 51.27 | 1576.86 | 42.33 | 72.53 | 76.70 | 62.40 | 6.6%↓ | 62.40 |
| | PMQ | 1.58 | 63.32 | 48.47 | 1470.23 | 35.77 | 67.26 | 71.30 | 57.23 | 11.8%↓ | 57.22 |
| DeepSeek-VL2-T | 16-bit | 16.00 | 72.08 | 49.47 | 1554.01 | 39.89 | 74.77 | 80.30 | 63.30 | | 63.30 |
| | Uni | 3.00 | 67.10 | 46.53 | 1560.91 | 38.33 | 70.85 | 77.4 | 60.04 | 3.3%↓ | 60.04 |
| | Uni | 2.00 | 1.12 | 1.00 | 448.38 | 0.00 | 4.93 | 0.00 | 1.41 | 61.9%↓ | 1.41 |
| | Hessian [29] | 2.59 | 66.68 | 42.36 | 1566.27 | 29.79 | 69.20 | 70.02 | 55.61 | 7.7%↓ | 55.61 |
| | Hessian [29] | 2.12 | 54.33 | 39.06 | 1490.27 | 30.00 | 57.46 | 71.03 | 50.58 | 12.7%↓ | 50.38 |
| | Hessian [29] | 1.63 | 25.51 | 30.02 | 998.70 | 15.03 | 30.00 | 66.56 | 33.42 | 29.88%↓ | 33.42 |
| | PMQ | 2.59 | 70.10 | 46.93 | 1564.56 | 34.00 | 72.15 | 74.10 | 59.45 | 3.8%↓ | 59.46 |
| | PMQ | 2.12 | 61.42 | 39.73 | 1515.26 | 31.33 | 63.99 | 70.90 | 53.47 | 9.8%↓ | 53.47 |
| | PMQ | 1.63 | 25.51 | 34.67 | 1230.16 | 25.52 | 39.44 | 63.10 | 37.65 | 25.7%↓ | 37.65 |

Reading [MINE]:

- **Six printed averages do not match their rows**: L Uni 3.00 (71.01 against 73.10), L Hessian 2.08 (61.58 against 63.08), L PMQ 1.59 (65.35 against 65.53), S Hessian 2.58 (61.79 against 61.59), S Hessian 1.58 (53.59 against 53.39), T Hessian 2.12 (50.58 against 50.38). For L Uni 3.00 the OCRBench cell 90.80 is above the 16-bit 81.30; a value of 80.37 would reproduce the printed 71.01. Three Hessian rows are printed exactly 0.20 above their cells. Two subscripts do not match the printed averages either (L Uni 3.00: 1.66 points printed as 1.6; L Hessian 2.57: 4.88 printed as 4.7).
- **Identical cells in different rows**: MMStar for L is 60.00 for both Hessian and PMQ at 2.57 bits and 56.93 for both at 2.08 bits (with about 49.4 in place of 56.93 the Hessian row would reproduce its printed 61.58); MMBench for T at 1.63 bits is 25.51 for both methods; OCRBench for S PMQ is 76.70 at both 2.58 and 2.07 bits. For T at 1.63 bits a shared floor is a possible cause: [FROM MEMORY] MMBench is multiple choice with mostly four options, so about 25 is chance level.
- PMQ minus Hessian on the printed averages: L +2.81 / +6.37 / +6.77; S +1.87 / +3.94 / +3.64; T +3.84 / +2.89 / +4.23 (high, middle, low width). Over the 45 averaged cells PMQ is ahead in 39, tied in 3 and behind in 3 (S 1.58 AI2D 67.26 against 67.77; T 2.12 OCRBench 70.90 against 71.03; T 1.63 OCRBench 63.10 against 66.56). On MME, which is not averaged, Hessian is ahead at L 1.59 (1580.33 against 1512.71) and T 2.59.
- PMQ at about 2.6 bits is below uniform 3-bit GPTQ on all three models: -0.41 (L), -3.12 (S), -0.59 (T) on the printed averages.
- Loss against 16-bit in points: L 2.07 / 4.72 / 7.32; S 5.38 / 6.64 / 11.81; T 3.85 / 9.83 / 25.65. In relative terms the L loss at 2.57 bits is 2.8%.
- The claim that loss falls as model size grows (p.10) holds at the two lower widths and for uniform 3-bit; at the highest width S (5.38) loses more than T (3.85).
- Not monotone in bits: S AI2D is 72.53 at 2.07 bits and 69.53 at 2.58; L MMMU is 46.67 at 1.59 bits and 44.00 at 2.08.
- Quantized models above the 16-bit model: on MME, S Uni 3.00 (1669.77) and S PMQ 2.58 (1674.45) against 1654.30, and T Uni 3.00, Hessian 2.59 and PMQ 2.59 against 1554.01; S Uni 3.00 on MMBench (78.69 against 78.61); L Uni 3.00 on AI2D (82.90 against 82.32).
- Uniform 2-bit GPTQ does not collapse on L (58.60, -14.07) and equals Hessian at 1.59 bits there (58.58).

### Table 5 (p.11): PMQ and OTP, quality, size and speed

| Model | Bits | PMQ | OTP | Uni | LM-Eval% | VLM-Eval% | Params.(GB) | Act Params.(GB) | Speedup |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8 × 7b | 16.00 | - | - | - | 71.29 | - | 96.80 | 26.31 | 1.00× |
| | 2.00 | - | - | yes | 42.67 | - | 13.61 | 3.70 | 1.72× |
| | 2.05 | yes | - | - | 63.25 | - | 13.41 | 3.73 | 1.67× |
| | 2.05 | yes | yes | - | 62.68 | - | 13.41 | 3.23 | 1.80× |
| Mixtral 8 × 22b | 16.00 | - | - | - | 76.33 | - | 281.24 | 76.49 | 1.00× |
| | 2.00 | - | - | yes | 50.44 | - | 38.08 | 10.35 | 1.95× |
| | 2.05 | yes | - | - | 67.94 | - | 38.35 | 10.42 | 1.80× |
| | 2.05 | yes | yes | - | 66.50 | - | 38.35 | 9.03 | 1.87× |
| DeepSeek-VL2-S | 16.00 | - | - | - | - | 69.04 | 32.39 | 4.95 | 1.00× |
| | 2.00 | - | - | yes | - | 39.43 | 4.54 | 0.81 | 1.62× |
| | 2.07 | yes | - | - | - | 62.40 | 4.59 | 0.84 | 1.62× |
| | 2.07 | yes | yes | - | - | 60.92 | 4.59 | 0.52 | 1.92× |
| DeepSeek-VL2-L | 16.00 | - | - | - | - | 72.67 | 54.95 | 8.27 | 1.00× |
| | 2.00 | - | - | yes | - | 58.60 | 7.85 | 1.18 | 1.78× |
| | 2.08 | yes | - | - | - | 67.95 | 7.92 | 1.19 | 1.77× |
| | 2.08 | yes | yes | - | - | 66.42 | 7.92 | 0.79 | 1.86× |

Caption facts: sizes include quantizer parameters (scale and zero point); activated size and speedup are measured on C4 and M4. The speedup is the ratio of average token generation times on 128 C4 samples of 2048 tokens for LLMs and 128 M4 VQA samples for VLMs (p.12).

Derived [MINE]:

| Model | Size ratio 16-bit / PMQ | Effective bits per weight, PMQ (Uni 2-bit) | Activated size cut by OTP | Score change PMQ to PMQ+OTP | Speed gain from OTP |
|---|---|---|---|---|---|
| Mixtral 8 × 7b | 7.22× | 2.22 (2.25) | 13.4% | -0.57 | +7.8% |
| Mixtral 8 × 22b | 7.33× | 2.18 (2.17) | 13.3% | -1.44 | +3.9% |
| DeepSeek-VL2-S | 7.06× | 2.27 (2.24) | 38.1% | -1.48 | +18.5% |
| DeepSeek-VL2-L | 6.94× | 2.31 (2.29) | 33.6% | -1.53 | +5.1% |

- Effective bits are 16 × Params / 16-bit Params. The stored models cost 2.2 to 2.3 bits per weight, not the nominal 2.05 to 2.08, once quantizer parameters are counted.
- For Mixtral 8×7b the 2.05-bit PMQ model is printed smaller than the uniform 2.00-bit model (13.41 against 13.61 GB). No explanation is given.
- PMQ is not faster than uniform 2-bit: 1.67× against 1.72×, 1.80× against 1.95×, 1.62× against 1.62×, 1.77× against 1.78×.
- The 16-bit Mixtral baselines run on two and four GPUs and the quantized models on one, so those speedups include the removal of multi-GPU execution.
- Text against table (p.12): the text says OTP cuts activated parameters by about 20 to 33% with about 1% average loss and adds 10 to 20% speed. The table gives cuts of 13.4, 13.3, 38.1 and 33.6%, losses of 0.57, 1.44, 1.48 and 1.53 points (mean 1.255) and speed gains of 7.8, 3.9, 18.5 and 5.1%.
- The DeepSeek-VL2-S uniform row has 39.43 here and 39.44 in Table 4.

### Table 6 (p.11): pruning methods at fixed bits

| Model | Method | Pruning ratio (%) | Bits | PPL | Score |
|---|---|---|---|---|---|
| Mixtral 8 × 7b | PMQ | 0 | 2.05 | 5.91 | - |
| | PMQ | 0 | 1.69 | 7.78 | - |
| | PMQ+ODP [1] | 21.27 | 2.05 | 6.62 | - |
| | PMQ+OTP | 23.10 | 2.05 | 6.45 | - |
| DeepSeek-VL2-S | PMQ | 0 | 2.07 | - | 62.40 |
| | PMQ | 0 | 1.64 | - | 58.46 |
| | PMQ+random | 16.67 | 2.07 | - | 52.69 |
| | PMQ+OTP | 33.51 | 2.07 | - | 60.92 |

The pruning ratio is the average share of routed experts pruned during evaluation; PPL is WikiText2; the score is the five-benchmark average (caption). [MINE] On Mixtral, OTP keeps 1.54 of 2 experts on average (the second expert is dropped for 46.2% of token-layer pairs) and raises perplexity by 0.54 (9.1%); ODP keeps 1.57 and raises it by 0.71. On DeepSeek-VL2-S, OTP keeps 3.99 of 6 experts at a cost of 1.48 points; random pruning of one expert in six (16.67%) costs 9.71. Dropping the bit-width from 2.07 to 1.64 saves 20.8% of the bits and costs 3.94 points; the value 58.46 is also the printed Hessian average at 2.07 bits in Table 4.

### Table 7 (p.12): harder language tasks, Mixtral 8×7b

| Method | Bits | GSM8K | HumanEval (p@10) | NIAH |
|---|---|---|---|---|
| 16-bit | 16.00 | 58.30 | 59.15 | 100.00 |
| Uniform | 3.00 | 38.13 | 29.88 | 98.48 |
| Uniform | 2.00 | 0.00 | 0.00 | 0.00 |
| BSP | 2.54 | 4.25 | 3.21 | 42.21 |
| Hessian | 2.54 | 33.59 | 25.49 | 100.00 |
| Hessian | 2.05 | 17.24 | 7.84 | 93.45 |
| PMQ | 2.54 | 37.67 | 29.34 | 100.00 |
| PMQ+OTP | 2.54 | 36.44 | 27.92 | 100.00 |
| PMQ | 2.05 | 19.97 | 11.83 | 100.00 |
| PMQ+OTP | 2.05 | 20.91 | 11.71 | 100.00 |

Reading [MINE]:

- Every compressed model loses a large part of the generative tasks. Retained share of the 16-bit score: uniform 3-bit 65.4% of GSM8K and 50.5% of HumanEval; PMQ 2.54 bits 64.6% and 49.6%; PMQ 2.05 bits 34.3% and 20.0%. On the eight zero-shot tasks the same models lose 2.2, 3.8 and 8.0 points (Table 2). The paper notes that the drop is more pronounced on these tasks (p.12).
- PMQ against Hessian: +4.08 GSM8K and +3.85 HumanEval at 2.54 bits; +2.73 and +3.99 at 2.05 bits.
- PMQ at 2.54 bits is level with uniform 3-bit (37.67 against 38.13, 29.34 against 29.88).
- OTP costs 1.23 and 1.42 points at 2.54 bits. At 2.05 bits GSM8K rises from 19.97 to 20.91 with pruning, which the paper does not comment on.
- The needle test is saturated at 100.00 for every PMQ row and for Hessian at 2.54 bits, so it does not separate them.
- [FROM MEMORY] HumanEval has 164 problems. Seven of the nine non-zero HumanEval entries are not multiples of 100/164, so pass@10 is presumably estimated from more than ten samples per problem; the sampling settings are not given.

### Table 8 (p.12): memory and throughput

| Model | GPU | Loading memory | Token/s |
|---|---|---|---|
| Mixtral 8×7b | 2×A100 | 96.8 GB | 23 |
| Mixtral 8×7b | 1×3090 | OOM | - |
| MC# 2.54-bit | 1×3090 | 16.4 GB | 53 |
| DeepSeek-VL2-L | 1×A100 | 55.0 GB | 36 |
| DeepSeek-VL2-L | 1×3090 | OOM | - |
| MC# 2.59-bit | 1×3090 | 8.9 GB | 65 |

Input length 2048 tokens, output length 512 (p.13). The gains are attributed to PMQ, HQQ-based CUDA kernels and OTP together (p.13). [MINE] 53/23 = 2.30× and 65/36 = 1.81× in tokens per second, across different hardware (A100 against RTX 3090) and, for Mixtral, two GPUs against one; memory ratios 5.90× and 6.18×. The text says 52 tokens/s (p.13) where the table says 53. The caption and the text (p.13) speak of a comparison with a dense LLM; the table has no dense model. Batch size and whether OTP is active in the MC# rows are not stated in the table.

### Printed values in figures

- **Fig. 11 (p.11)**, Mixtral 8×7b, MMLU 5-shot against average bit-width. Uniform: 64.02 (at 3 bits) and 34.05 (at 2 bits). MC# curve, from the highest to the lowest width: 61.19, 58.3, 55.08, 50.7, 49.84, 45.98, 41.67, 38.35, 33.44. The bit-widths are not printed beside the labels. The MC# point at the lowest width (33.44) is about level with uniform 2-bit (34.05). The "Others" markers are unlabelled.
- **Fig. 12 (p.11)**, DeepSeek-VL2-S, five-benchmark average. Uniform: 66.8 and 39.4 (Table 4: 66.78 at 3 bits, 39.44 at 2 bits). MC# curve from the highest width down: "63.7.1", 64.9, 64.4, 64.1, "62.4.0", 60.6, 60.3, 60.2, 58.5, 57.2. Anchors against the tables: 63.66 at 2.58 bits, 62.40 at 2.07, 58.46 at 1.64 (Table 6), 57.23 at 1.58. [MINE] The curve is not monotone: the 2.58-bit point (63.7) lies below the next three lower-bit points (64.9, 64.4, 64.1), so the configuration reported in Table 4 is dominated by the method's own cheaper configurations. Visual readings: the last marker sits at the 1.5 tick although Table 4 lists 1.58; several "Others" markers touch the MC# line, for example near 2.5 and 2.1 bits.
- **Fig. 2 (p.2)**, activated-parameter labels (y-values are not printed). (a) Mixtral 8×7B "MC-MoE": 2.0b, 1.6b, 1.3b; Mixtral 8×22B "MC-MoE": 5.5b, 4.5b, 3.6b; uniform 2-bit: 1.9b and 5.2b; 16-bit Mixtral, LLaMA1-7/13/33b, LLaMA2-7/13/34b, Phi2-2.7B, Gemma-2b and Gemma2-2.6b for reference. (b) DeepSeek-VL2-L MC#: 0.49b, 0.38b, 0.29b; DeepSeek-VL2-S MC#: 0.3b, 0.25b, 0.17b; uniform 2-bit: 0.39b (S) and 0.51b (L); 16-bit DeepSeek-VL2-T/S/L: 0.57b, 2.4b, 4.1b; Qwen2.5-VL-3/7B, InternVL3-1/2B (1b, 2.1b), Phi-3.5-Vision (4.2b). [MINE] The labels on the compressed curves match the activated sizes with pruning: Table 5's 3.23 GB and 9.03 GB are 1.6b and 4.5b at 2 bytes per 16-bit parameter, 0.52 GB is 0.26b and 0.79 GB is 0.40b. They are 20 to 29% below Table 3's activated parameters × bits / 16 for the DeepSeek models. Which accuracy (with or without pruning) is plotted against them is not stated.
- **Fig. 1 (p.1)**: axis ticks 87.1, 51.9, 24.2 and 8.3 GB; "×3.6" between the activated and total bars of Mixtral 8×7b and "×6.2" between those of DeepSeek-VL2-L (87.1/24.2 = 3.60 and 51.9/8.3 = 6.25 [MINE]); compressed bars labelled "DeepSeek-VL2-L 2.12bit" and "Mixtral 8×7b 2.05bit"; A100 80GB and 3090 24GB reference lines.
- **Figs. 9 and 10 (p.9)**, allocation rules against average bit-width (WikiText2 perplexity for Mixtral 8×7b; five-benchmark average for DeepSeek-VL2-S). No values printed. Visual reading: PMQ is best at every plotted width; for Mixtral the Frobenius-norm curve lies on the PMQ curve at the higher widths and separates from it at the lowest ones; Hessian is next, then gating frequency, then gating weight; the single uniform 2-bit marker lies near the gating-weight curve; in Fig. 10 all rules converge at the highest width and the PMQ marker there is lower than the one before it.
- **Fig. 13 (p.12)**, average mask ratio during router training on DeepSeek-VL2-S for $\lambda=1$ and $\lambda=2$. Axis ticks 0.24 to 0.32 (the axis title says %); the step axis is labelled from 1 to 1401. Visual reading: both curves start near 0.25 and are still rising at the end; the $\lambda=2$ curve stays above the $\lambda=1$ curve by less than one grid interval (0.01).
- **Figs. 6 and 7 (p.6)**, bit allocation at an average of 2 bits for Mixtral 8×7b (32 layers × 8 experts) and DeepSeek-VL2-S (26 layers × 64 experts). Visual reading: the DeepSeek map is mostly 3-bit and 1-bit cells with few 2-bit cells; the Mixtral map mixes all three. By D3 the numbers of 3-bit and 1-bit experts are equal in every block at this average.
- **Fig. 4 (p.4)**: colour-bar ticks 0.025 to 0.125 for the Frobenius loss, 0.04 to 0.16 (C4) and 0.05 to 0.25 (MATH) for the weight score, 0.04 to 0.16 (C4) and 0.050 to 0.200 (MATH) for the frequency. [MINE] The frequency range fits frequencies normalised to sum to one over the 8 experts (uniform 0.125), not $n_i$ per token under top-2 routing (uniform 0.25).

### Cross-check against the conference version (not in this PDF)

Source: `ptq/inbox/text/MC-MoE.txt`, text extraction only. Everything in this subsection is my comparison. The conference numbers below were afterwards compared with the tables in `ptq/papers/MC-MoE.md`, which were transcribed from rendered pages, and agree.

1. Table 2 above is identical, cell for cell and caption included, to the conference version's Table 2 (its p.8). The seven averages that do not reproduce are inherited.
2. The nine MC# labels of Fig. 11 equal the PMQ column of the conference version's MMLU 5-shot table for 2.54, 2.42, 2.30, 2.20, 2.05, 1.94, 1.81, 1.69 and 1.57 bits (its Table 6, p.16), and 34.05 is its uniform 2-bit value. That table also gives 70.60 for the 16-bit model and, for Hessian, 58.22, 54.09, 51.37, 47.01, 43.51, 38.62, 33.87, 33.04, 31.96.
3. WikiText2 perplexities behind Fig. 9 (its Table 7, p.16): 16-bit 3.84; uniform 2-bit 16.38; BSP 2.54 bits 13.61; PMQ 5.09, 5.25, 5.45, 5.72, 5.91, 6.49, 6.81, 7.78, 8.50 from 2.54 down to 1.57 bits; Hessian 5.41, 5.81, 5.86, 6.58, 6.65, 7.88, 8.45, 10.18, 14.20 (two of its bit labels are misprinted there). Table 6 here agrees with 5.91 at 2.05 and 7.78 at 1.69.
4. Table 5 here: the Mixtral 16-bit, uniform and PMQ rows are the conference rows. The two rows marked OTP are identical to the conference rows for PMQ+ODP at 2.05 bits (62.68 / 13.41 / 3.23 / 1.80× and 66.50 / 38.35 / 9.03 / 1.87×; its Table 4, p.10). The 13% cut in activated size in those rows fits ODP's reported pruning of about 15% and not the 23.10% that Table 6 gives for OTP. The most likely reading is that the Mixtral rows were carried over with the column renamed, so this paper contains no LM-Eval, activated-size or speed measurement of OTP on Mixtral.
5. Table 7 here: all rows are the conference rows (its Table 9, p.18) except the two PMQ+OTP rows, which replace PMQ+ODP (35.25 / 27.58 / 100.00 at 2.54 bits and 18.04 / 10.02 / 99.26 at 2.05 bits). OTP is therefore better than ODP by 1.19 and 0.34 points at 2.54 bits and by 2.87 and 1.69 at 2.05 bits on GSM8K and HumanEval.
6. Table 6 here: the ODP row (21.27%, 6.62) is not a conference number. There ODP at 2.05 bits has perplexity 6.22 with 14.88% average pruned parameters, the median threshold without token protection 6.48 at 15.18%, and fixed thresholds of 0.6 and 0.7 give 6.64 at 19.25% and 6.89 at 22.43% (its Tables 11-12, p.19). How ODP was set to reach 21.27% here is not said, and the two papers may measure the ratio differently.
7. Table 8 here: the conference table (its Table 14, p.20) has 16.2 GB and 52 tokens/s for the 2.54-bit model on one RTX 3090, which is the 52 still quoted in the text of this version, and it contains LLaMA2-13b rows (26.0 GB, 46 tokens/s on one A100, LM-Eval 65.19) that this version dropped while keeping the sentence about beating a dense model.
8. Setup: the conference version uses the same calibration (C4, 128 × 2048) and reports 90 minutes for mixed-precision GPTQ on Mixtral 8×7b (its p.16).

## Ablations and sensitivity

- **Allocation rule (Sec. 4.2.1; Figs. 9-10; Hessian rows of Tables 2, 4, 7).** Single-factor rules against PMQ, shown as curves. The paper's reading: frequency beats routing weight; the Frobenius-norm rule and PMQ beat Hessian; above 2 bits the Frobenius-norm rule and PMQ are similar and below 2 bits PMQ pulls ahead (pp.8-9). Numbers exist only for Hessian. [MINE] By D5 the Frobenius-norm rule already contains usage, which fits the near-coincidence above 2 bits. The text also mentions an improvement over random assignment (p.8), but neither figure has a random curve.
- **Pareto plots (Sec. 4.2.3; Figs. 11-12).** PMQ against uniform and against unlabelled "Others" (random configurations and the rules of Figs. 9-10). The paper concludes that PMQ is on the Pareto frontier for both model types and that the flatter DeepSeek-VL2-S curve shows VLMs to be better suited to mixed precision (p.11). [MINE] Fig. 12's own curve is not monotone. On slopes: from the highest to the lowest width PMQ loses 13.01 points on Mixtral 8×7b (67.50 to 54.49), 6.43 on S, 5.25 on L and 21.80 on T (59.45 to 37.65), so the flatness holds for S and L and not for T, and the metrics differ between the two model families.
- **Sparsity weight $\lambda$ (Sec. 4.3.1; Fig. 13).** Only the training-time mask ratio is shown, for $\lambda\in\{1,2\}$ on DeepSeek-VL2-S; $\lambda=1$ reaches about 30% and is used for all results (p.12). No accuracy is reported for $\lambda=2$ or any other value. [MINE] Doubling $\lambda$ moves the ratio by less than 0.01, so the claimed control over the pruning ratio (p.3) is not demonstrated; no result at any other target ratio exists.
- **Pruning method (Sec. 4.3.2; Table 6).** OTP against ODP on Mixtral (perplexity only, ratios 23.10% and 21.27%) and against random pruning on DeepSeek-VL2-S (ratios 33.51% and 16.67%). Also OTP against lowering the bit-width: [MINE] OTP at 2.05 bits and 23.10% pruning runs 2.05 × 0.769 = 1.58 expert bits per routed slot and has perplexity 6.45, against 7.78 for PMQ at 1.69 bits; on DeepSeek-VL2-S 60.92 against 58.46. Memory is unchanged by OTP, so the comparison is on compute only.
- **Component ablation (Table 5).** Uniform 2-bit, PMQ, PMQ+OTP. [MINE] PMQ over uniform 2-bit at nearly equal size: +20.58 and +17.50 (Mixtral 8×7b, 8×22b), +22.97 (S), +9.35 (L). There is no OTP-only row (OTP on a 16-bit or uniformly quantized model).
- **Exponents $\alpha$, $\beta$, $\gamma$.** Not ablated and not stated in this paper. Outside the PDF: the conference version fixes $\gamma=2$ and sweeps $\alpha,\beta\in\{1,1.5,2\}$ on Mixtral 8×7b at 2 bits, with WikiText2 perplexity 5.92, 5.92, 5.91 ($\alpha=1$; $\beta=1,1.5,2$), 5.92, 5.91, 5.96 ($\alpha=1.5$) and 5.91, 5.96, 5.95 ($\alpha=2$) (its Table 10, p.18). The whole grid spans 0.05 perplexity, and it never includes $\alpha=\beta=0$.
- **Not ablated anywhere**: the option set {1, 2, 3} and the forced 3-bit and 2-bit experts; 4 bits for attention, gating and shared experts; per-block against global budgets; the calibration set and its size (Fig. 4 shows that C4 and MATH give different maps, without an accuracy consequence); the base quantizer; the router design of Table 1, $\tau$, the 4096 training samples, prefix against arbitrary masks; renormalisation of the kept gates; seeds.

## Limitations

**Stated by the authors.** There is no limitations section. The nearest statements: compression loss is more pronounced on GSM8K, HumanEval and the needle test, as for other MoE compression methods (p.12); without the sparsity term the router learns to keep everything (p.8); bit-widths cannot be changed dynamically at inference, which is why pruning is used there (p.4); hardware-specific optimisation is left to future work (p.13).

**Mine.**

1. **Baselines are weak or unmatched.** (a) The only uniform baseline is plain GPTQ at 2 and 3 bits. PMQ at about 2.5 bits never beats uniform 3-bit (-1.59, -0.41, -3.12, -0.59), and there is no equal-budget baseline other than Hessian and BSP, for example blocks alternating between 2 and 3 bits. The uniform rows are labelled exactly 2.00 and 3.00 bits, whereas a 2.0-bit expert average with 4-bit attention is labelled 2.05 to 2.12; this suggests that the uniform baselines also put attention, gating and shared experts at 2 or 3 bits, which would confound the comparison with the precision of the router. The paper does not say. (b) The paper says PMQ is orthogonal to other quantizers (pp.2, 4, 13) but in this version only ever combines it with GPTQ, whose 2-bit result is the collapse that PMQ is measured against. The conference version has one table with OmniQuant's learnable clipping as base quantizer (recorded in `MC-MoE.md`); it is not carried over. (c) The Hessian baseline is undocumented. (d) BSP exists for one model, in the authors' re-run. (e) For OTP, ODP is run on Mixtral only, at a different ratio and with perplexity only; on DeepSeek-VL2 the comparison is random pruning at half the ratio. The obvious rule-based baselines for $k=6$ are missing: fixed top-4 (33.3%, the same ratio as OTP's 33.51%) and a threshold on cumulative gate mass.
2. **No seeds, no variance.** Calibration sequences and router training data are randomly sampled and the training uses Gumbel noise, yet every number is a single run. The tables themselves show the noise: task scores that rise when bits fall (Table 2), a Pareto curve that dips at its highest-bit point (Fig. 12), GSM8K rising after pruning (Table 7). Gaps such as PMQ against Hessian at 2.54 bits (0.32) or OTP against ODP (6.45 against 6.62 at different ratios) cannot be judged.
3. **Evaluation.** Not perplexity-only, to its credit: eight zero-shot tasks, three harder tasks, six multimodal benchmarks. But the harder tasks cover one model; the OTP-against-ODP comparison is perplexity only; Mixtral 8×22b has only an aggregate in Table 5; the headline claims rest on multiple-choice averages while GSM8K and HumanEval keep 20 to 65% of their 16-bit scores.
4. **Calibration and test separation.** C4 calibration and WikiText2 or harness evaluation do not overlap. For the VLMs, M4 supplies the usage statistics and the OTP training data; its overlap with the evaluation benchmarks is not discussed. Hyper-parameters are chosen on what is reported: the conference version's only sweep of $\alpha$, $\beta$ is scored on WikiText2 perplexity, and $\lambda$ is picked from a training curve of the evaluated model.
5. **Unreported overhead.** Cost of the $\epsilon$ sweep; OTP training time, memory and steps; router cost at inference; quantizer metadata (effective 2.2 to 2.3 bits against nominal 2.05 to 2.08, my arithmetic on Table 5). Speedups compare different GPU counts (Table 5) and different GPUs (Table 8). Activated parameters are a proxy: OTP's cut of 33.6% on DeepSeek-VL2-L buys 5.1% speed.
6. **Claims the tables do not support.**
   - Abstract and p.2: a 1.7% drop at 2.57 bits on DeepSeek-VL2. Table 4 and p.10 give 2.1 (2.07 points; 2.8% relative). 1.66 is the drop of the uniform 3-bit row. The 0.49b activated size quoted with it (p.2) matches a configuration with OTP (my scaling of Table 5: about 0.74b without, 0.49b with), for which no 2.57-bit accuracy is tabulated.
   - Abstract: OTP removes 20% of expert activations with under 1% loss. Table 5 has losses of 1.44 to 1.53 points on three of four models, p.12 itself says 1.5 for DeepSeek-VL2-S, and the Mixtral rows coincide with the conference ODP rows.
   - p.12: activated parameters cut by 20 to 33% and speed up by 10 to 20% (Table 5: 13 to 38% and 3.9 to 18.5%).
   - Abstract, pp.2, 3, 11: Pareto-optimal trade-off. The integer program is optimal only for its own surrogate cost. Empirically the curve of Fig. 12 is not monotone, so its 2.58-bit point is dominated by three of the method's own lower-bit points.
   - p.6: at most 0.08 bits of overhead from the 4-bit parts (0.09 to 0.13 for DeepSeek-VL2-T).
   - p.10: Hessian 0.2 behind at 2.54 bits and 9.4 behind at 1.57 (0.32 and 8.58 on the printed averages); uniform 3-bit losses of 1.3 to 3.3 (smallest printed: 1.6).
   - p.13 and the conclusion: a compressed MoE model beats a dense model in memory, accuracy and speed. This version tabulates no dense model; the only evidence is Fig. 2, whose accuracies are not printed.
   - p.3: OTP scales robustly to more experts. It is compared with another pruning method on DeepSeek-VL2-S only, and there only with random pruning.
   - Abstract: minimal accuracy degradation. At 2.05 bits Mixtral keeps 34.3% of GSM8K and 20.0% of HumanEval.
7. **Method limits.** One average per block, so no bits move between layers (D4b). Usage is counted about three times (D5). Errors are assumed additive (D6). The allocation depends on the calibration domain, which Fig. 4 shows and no experiment controls. Statistics come from the 16-bit model; routing after quantization is never checked. The router is quantized to 4 bits without a test. Weights only.
8. **OTP limits.** Prefix masks only; trained for one compressed model, so a new router per bit-width is presumably needed; the pruning ratio is an outcome of $\lambda$, not a setting; training needs backpropagation through the whole model, so MC# as a whole is no longer training-free; the gap between soft masks in training and hard masks at inference is not discussed; memory is unchanged.
9. **Provenance.** The Mixtral results are those of the conference version, except the ODP and OTP rows of Table 6, the two OTP rows of Table 7, the compressed row of Table 8 and the router shapes of Table 1. Two rows labelled OTP in Table 5 coincide with conference ODP rows (cross-check, item 4). Residues of the earlier text remain: "MC-MoE" in Fig. 2(a) and p.13, the 52 tokens/s, the dense-model sentence, and a conclusion that still names multimodal models as future work.

**Internal inconsistencies, as printed** (beyond those already listed under Results):

- Table 8 labels the DeepSeek-VL2-L row "MC# 2.59-bit" and Fig. 1 labels it "2.12bit"; Table 4 gives 2.57, 2.08 and 1.59 for L, and 2.59 and 2.12 are widths of T. [MINE] Extrapolating Table 5's 7.92 GB at 2.08 bits gives about 9.6 GB at 2.57 bits, against 8.9 GB in Table 8.
- Sizes: Fig. 1 has 87.1 and 24.2 GB (Mixtral total and activated) and 51.9 and 8.3 GB (DeepSeek-VL2-L); Table 5 has 96.80 and 26.31, 54.95 and 8.27; the introduction says nearly 90 GB and Table 8 says 96.8 GB.
- Fig. 10 against Table 4 (visual reading): the Hessian marker at the lowest width lies between the 40 and 50 grid lines, while Table 4 prints 53.59 for Hessian at 1.58 bits. The PMQ markers agree with the tables.
- Notation: $N$ and $b$ in Eq. 3; $b$ and $k$ in Eq. 7; $\alpha$ for a scale and for an exponent; $G(\mathbf t_i)_k$ in Eq. 11 and $G(\mathbf t_{i,j})_k$ in the text below it; unbalanced parentheses in the denominator of Eq. 13.
- Captions of Tables 2 and 4 define "Uni" as 2-bit although both tables have 3-bit Uni rows. Table 5's caption has "MMoE-LLMs"; Fig. 13's caption "DeepSeek-VLs2-S"; Fig. 3(a) labels two experts $E_1$; Fig. 5's caption gives expert ranges 0-8 and 0-64 for 8 and 64 experts.
- Table 8 is captioned as a latency comparison and reports tokens per second.

## Relation to other work in this project

- **`MC-MoE.md` (the conference version; note written in parallel with this one).** PMQ is the same method, and the Mixtral numbers here are that paper's (cross-check under Results). What changes: the rule-based ODP, which protects important tokens using attention scores, is replaced by the trained OTP, which needs only the hidden state and the gate weights at inference; DeepSeek-VL2 is added; the stated bound on the overhead of the 4-bit parts moves from 0.05 to 0.08 bits. What this version drops: the table with OmniQuant as base quantizer (68.80 / 64.01 / 55.79 against GPTQ's 67.50 / 63.25 / 54.49 at 2.54 / 2.05 / 1.57 bits, Table 8 there), the dense LLaMA2 rows, the sweep of $\alpha$ and $\beta$, the per-width Hessian and perplexity tables, the random-allocation curve and the latency table over batch sizes. That note reaches the same reading of the cost as D5 here (usage counted three times) and decodes the Mixtral allocation maps: at 2.05 bits 90 / 76 / 90 experts are at 1 / 2 / 3 bits, as D3 requires, and the 2-bit level is used about as little as the constraints allow. Fig. 7 here shows the same polarization for DeepSeek-VL2-S (visual reading). It also records the seven non-reproducing averages of Table 2 as present in the source.
- **`GPTQ.md`.** MC# uses GPTQ unchanged and its calibration recipe (128 segments of 2048 tokens from C4, as recorded there). PMQ only decides the bit-width per expert.
- **`BiLLM.md` (same first author).** The 1-bit scale of Eq. 4 is BiLLM's; that note records the same ambiguity between a per-matrix and a per-row scale. BiLLM needs residual binarization of salient weights and about 1.1 bits to keep dense models usable. MC# applies plain sign-and-scale binarization to whole experts and relies on the integer program to pick experts that matter little. Whether BiLLM-style 1-bit experts would allow more of them is untested.
- **`SliMLLM.md` (same first author).** SliM-LLM allocates bits across weight groups inside a layer and reports Mixtral 8×7B at 2 bits: GPTQ 16.38, SliM-LLM 7.44 (Table 11 there). 16.38 is also the conference version's uniform 2-bit number, which suggests that the two papers share the GPTQ baseline, and PMQ's 5.91 at 2.05 bits is well below SliM-LLM's 7.44. SliM-LLM argues that its search beats a HAWQ-V2-style integer program (Table 4 there); MC# uses an integer program and treats a Hessian criterion as the weaker baseline. The two agree that Hessian-based allocation is not the best choice.
- **`AlphaQ.md`.** A later paper built against PMQ, and its note already carries a provenance cross-check of the PMQ source. Three points bear on MC#. (a) Calibration dependence: PMQ at 2.5 bits calibrated on C4, MATH or GitHub-Code gives MMLU 55.8 / 47.4 / 45.0, HumanEval 29.3 / 13.7 / 25.1 and GSM8K 37.7 / 41.0 / 29.6 (Fig. 1 there). MC# shows the differing C4 and MATH maps (Fig. 4) and never tests the consequence. (b) A much stronger uniform baseline: AlphaQ reports uniform 2-bit Mixtral 8×7B at perplexity 6.30 (Table 9 there) for the same 13.61 GB footprint where the conference version of MC# reports 16.38; that note records that the AlphaQ paper gives no explanation. If 6.30 is right, PMQ's margin at 2 bits is 0.4 perplexity and not 10. (c) Per-block budgets: AlphaQ finds a global budget better than per-block budgets in its pipeline, which is the restriction derived in D4(b). The same note records that AlphaQ's PMQ rows for Mixtral do not match the source, so the size of its gain over PMQ is itself unsettled.
- **`EAQuant.md`.** Its weight-only table lists MC-MoE at 5.72 (2.2 bits) and 5.91 (2.05 bits) next to its own 5.65 at uniform 2 bits with 16-bit activations on Mixtral 8×7B (Table 7 there). A rotation-based uniform 2-bit pipeline thus matches PMQ's perplexity without mixed precision, with the caveats that note lists (WikiText2 calibration and no source for some rows). EAQuant keeps the router at 8 bits and argues that routing is sensitive; MC# quantizes the gate to 4 bits and does not look at routing.
- **`MoEQuant.md`.** Orthogonal lever: balanced self-generated calibration and a gate-weighted Hessian at 3 and 4 bits. Open question 10 of that note (load-aware bit allocation by usage times sensitivity) is what PMQ does. Both papers show that perplexity and multiple-choice accuracy hide large losses on GSM8K and HumanEval. MoEQuant's intra-expert weighting uses the gate score of each token; PMQ uses only its mean.
- **`AQLM.md`, `EvaluatingQuantizedLLMs.md`.** AQLM reports Mixtral 8×7B at 1.98 bits with perplexity 4.61 against its own 16-bit 3.46 (Table 3 there; different context length and far more calibration data) and leaves the gate unquantized because quantizing it hurt. The evaluation study finds no gain from a 16-bit gate on LAMBADA. MC#'s 4-bit gate sits between the two and adds no evidence. MC# names codebook methods as compatible with PMQ (p.4) without trying one.
- **`ReasoningPTQ.md`.** That note records MoE models as more quantization-sensitive than dense ones, mostly on code (HumanEval+ keeps 69.7 to 75.3% at ternary precision with training). MC#'s Table 7 points the same way for PTQ at 2 to 3 bits: 20 to 50% of HumanEval pass@10 is kept.
- **`BAQ.md`, `AMQ.md`, `Q-Palette.md`.** Bit allocation for dense models at the level of columns or layers: closed-form water-filling on Hessian-weighted loss (BAQ), black-box search with a proxy quantizer (AMQ, which uses HQQ as the proxy where MC# uses it as the storage backend), fractional bits with a memory budget (Q-Palette). PMQ is the expert-level counterpart with two differences: a usage-weighted cost, and a fixed budget per block where those methods allocate globally.
- **`QuantizationSurvey.md`.** Its deployment example for DeepSeek-V3 keeps dense parts at W8A8 and MoE experts at W4A8. MC# follows the same split of treating experts more aggressively than the rest, at far lower precision and without activation quantization.
- **What MC# adds to this project**: expert-level bit allocation below 2.5 bits with 1-bit experts; the first low-bit results on an MoE VLM family (DeepSeek-VL2 L, S, T); a learned per-token choice of how many routed experts to run. **What it leaves open or contradicts**: its uniform 2-bit baseline is far weaker than the uniform 2-bit Mixtral results recorded in `AlphaQ.md` and `EAQuant.md`; its Pareto claim is contradicted by its own Fig. 12.

## Open questions and research hooks

1. **Global budget.** Solve one knapsack over all experts of all blocks at the same model average, with $\epsilon$ measured at the final logits so that costs are comparable across layers. Prediction from D4(b) and from `AlphaQ.md`: lower perplexity than per-block PMQ at equal bits, most of all below 2 bits.
2. **Usage exponent.** Sweep the effective frequency exponent with $\gamma=2$, including $\alpha=\beta=0$ (pure additive error), on DeepSeek-VL2 and not only Mixtral. State whether $\epsilon$ is taken at the layer or at the logits. D5 predicts that $\alpha=\beta=0$ is already close above 2 bits.
3. **Additivity test.** Quantize pairs of experts jointly and compare the measured error with $\epsilon_i^2+\epsilon_{i'}^2$, for co-activated pairs in one layer and for pairs in adjacent layers. If cross terms are large, replace Eq. 7 by a quadratic knapsack restricted to the most co-activated pairs.
4. **Calibration robustness.** Compute allocations from C4, MATH, code and M4 for the same model; report their overlap and the accuracy of each on every task family. Then solve a min-max version of Eq. 7 over the calibration domains.
5. **Stronger base quantizer.** Re-run PMQ on a pipeline whose uniform 2-bit Mixtral model does not collapse (rotation plus GPTQ, or a vector quantizer). Is the gain over uniform at equal bits still present when the uniform 2-bit perplexity is about 6 rather than the conference version's 16.38?
6. **Option set.** Compare {1,2,3} with {2,3}, {2,3,4} and {0,1,2,3} at equal budget, where 0 bits removes the expert. This folds static expert pruning into the knapsack and tests whether 1-bit experts are better than no expert.
7. **Routing drift.** Measure top-$k$ agreement between the 16-bit and the PMQ model per layer, and recompute $\phi_i$ on the quantized model. If usage shifts, iterate allocation and quantization.
8. **Rule-based baselines for $k=6$.** Fixed top-$m$ for $m=3,4,5$ and a cumulative gate-mass threshold on DeepSeek-VL2 at matched pruning ratios, with and without renormalising the kept gates. This tests the paper's untested premise that rules fail at large $k$.
9. **What OTP learns.** Report the distribution of kept experts per layer and per token type (image or text token), and compare with the entropy of the gate distribution. If the choice is predictable from the gate weights alone, FC1 is unnecessary and a rule suffices.
10. **Controlling the ratio.** Train OTP with a target-ratio constraint (for example an augmented Lagrangian on $\|\tilde M\|_1$) and report accuracy at 10, 20, 30, 40 and 50% pruning with seeds.
11. **Allocation aware of pruning.** After OTP, experts in low-rank positions are run less often. Recompute $\phi_i$ under OTP and re-solve Eq. 7; check whether bits move away from experts that are mostly pruned.
12. **The dip at 2.58 bits.** Repeat the DeepSeek-VL2-S sweep over several calibration draws to see whether the non-monotone point is noise or a systematic effect of forcing half of the experts to 3 bits (D3).
13. **Equal-size comparison.** Report file size with all metadata and compare methods at equal bytes; Table 5 implies 0.13 to 0.23 bits of overhead per weight (effective minus nominal, my arithmetic).
14. **Generative tasks.** Test whether allocations calibrated on reasoning or code data recover GSM8K and HumanEval at 2 to 2.5 bits; `AlphaQ.md` records 41.0 on GSM8K for MATH-calibrated PMQ against 37.7 for C4.
15. **Gate precision.** Quantize the gating module at 16, 8, 4 and 2 bits under PMQ and measure routing agreement and accuracy, to settle the disagreement between `AQLM.md` and `EAQuant.md` on one side and `EvaluatingQuantizedLLMs.md` on the other.

## Reproducibility

- **Given**: models (Table 3); calibration for the PMQ factors (C4, 128 × 2048 tokens; p.8); expert options 1, 2, 3 bits with block average 1.5 to 2.5; the two cardinality constraints; 4 bits for attention, gating and shared experts; GPTQ as quantizer; HQQ for storage and dequantization; OTP router shapes (Table 1), 4096 training items, $\lambda=1$; evaluation tool-kits (LM harness, VLMEvalKit); throughput protocol (2048 input and 512 output tokens); hardware.
- **Missing**: $\alpha$, $\beta$, $\gamma$; the definition of $N$ and of $\sigma_j$ for unselected tokens; whether $\epsilon$ is taken at the layer or model output and with which quantizer; all GPTQ settings and the grid granularity; how 1-bit experts are handled inside GPTQ and which scale convention is used; calibration data for GPTQ on the VLMs; whether the vision encoder is quantized; the Hessian baseline; the ODP and random-pruning settings behind Table 6; for OTP the optimizer, learning rate, steps, batch size, temperature schedule, initialisation, teacher model, loss normalisation and inference rule; evaluation settings (context length, shots, pass@10 sampling, needle protocol); batch size for Tables 5 and 8.
- **Seeds**: none. No repeated runs and no error bars.
- **Code**: no link in the PDF.
- **Runtime**: GPTQ on DeepSeek-VL2-L within 30 minutes (p.4); the integer program within one second (p.6). Nothing for the $\epsilon$ sweep or for OTP training.
- **Bottom line**: PMQ can be approximated from the PDF only after guessing the exponents and the definition of $\epsilon$; OTP cannot be reproduced from the PDF. Several printed averages cannot be reproduced even from the paper's own cells (Tables 2 and 4).
