# Quantization Degradation in Large Language Models: A Signal–Noise Perspective

- **PDF**: `ptq/inbox/pdf/SignalNoisePTQ.pdf`, 29 pages. The title on p.1 matches the paper named in the task (p.1 prints an en dash in Signal–Noise; the ledger row uses an ASCII hyphen).
- **Authors (p.1)**: Chenxi Zhou (1,2), Pengfei Cao (1,3; corresponding), Jinyu Ye (1), Bohan Yu (1,2), Haida Yu (1), Jiang Li (4), Jun Zhao (1,3), Kang Liu (1,3; corresponding).
- **Affiliations (p.1)**: (1) Key Laboratory of Cognition and Decision Intelligence for Complex Systems, Institute of Automation, Chinese Academy of Sciences, Beijing; (2) School of Advanced Interdisciplinary Sciences, University of Chinese Academy of Sciences, Beijing; (3) School of Artificial Intelligence, University of Chinese Academy of Sciences, Beijing; (4) College of Computer Science, Inner Mongolia University, Hohhot. Institute of Automation (CASIA) and UCAS logos head p.1.
- **Venue / status**: no venue is printed on any of the 29 pages; arXiv preprint. The layout (Results before Methods, Data availability and Code availability statements on p.15, Supplementary Figs. and Tables) resembles a journal manuscript. That is my inference, not a statement in the PDF.
- **arXiv stamp (p.1 margin)**: arXiv:2608.08188v1 [cs.AI], 8 Aug 2026.
- **Code (p.2 footnote 1; p.15)**: COSQuant toolkit, https://github.com/Cfish808/LLM-Compression-Tool. The code for the source-SNR decomposition and the cross-layer analysis is promised on publication, so it is not released with this version (p.15).
- **Kind of paper**: evaluation study plus an analysis framework. It proposes no quantization algorithm and contains no theorem and no algorithm box.

## Read coverage

- 29 pages total. Pages 1-14 (main text: Introduction, Results 2.1-2.4, Discussion, Methods 4.1-4.4) and pages 18-29 (Supplementary A-D, Supp. Tables 1-6, Supp. Figs. 1-5) read in full. Page 15 (data and code availability) read in full; the reference list on pp.15-17 was read as a list.
- Read both ways for every page: the page-marked text (`ptq/inbox/text/SignalNoisePTQ.txt`) and all ten rendered PDF chunks (`p001-003.pdf` to `p028-029.pdf`). Equations (1)-(19) and (S1)-(S19), Table 1, Supp. Tables 1-6 and all figures were checked on the rendered pages.
- Numbers that are printed inside figures were transcribed: the four medians in Fig. 1b, the 15 cells of the Fig. 2b heatmap, the fit statistics in Fig. 4c and Supp. Figs. 4c and 5c, and all 550 cells of the two heatmaps in Supp. Fig. 1. The Supp. Fig. 1 transcription was checked by recomputing task-type means against Table 1a (see Consistency checks under Results).
- **Not printed in the paper**: point values of curves and bars that carry no printed label (Figs. 1a, 1c, 3a-d, 4a, 4b, 4d, 4e; Supp. Figs. 2, 3, 4a/b/d/e, 5a/b/d/e). For these the first pass reports the paper's prose, printed axis ranges, and in a few places a qualitative visual reading that is labelled as such; no number in the first pass was read off a plot.
- **Plot readings added by the verification pass** (see Verification log): Fig. 3b-d and the last-block points of Supp. Figs. 4d and 5d were measured by pixel analysis of a 6000 x 8486 px render of the page, with the axis calibrated on the printed tick marks. I take them as good to about 0.05 dB (Fig. 3) and about 3% (NSR). A few gain, share and retention values were read by eye and are rougher. Every such number is marked *plot reading*. None of them is printed in the paper.
- Extraction caveat: in Fig. 3 the text extraction drops the minus signs of the S and N axes (it prints 30, 40, 50). The rendered axes are negative (-30 to -50 dB).
- What the paper does not contain: no perplexity results, no raw accuracy table (only retention), no table of SNR values, no quantizer or calibration settings, no runtime or hardware.
- No text addressed to an automated reader was found in the PDF.
- Anything marked [FROM MEMORY] is not in the PDF. Anything marked *mine* is my own derivation, arithmetic or judgement.

## Core problem

Bit-width is the usual label for how hard a model has been quantized, but models at the same bit-width can degrade very differently depending on model size, quantization method and task (p.1). The paper's motivating example is quoted from the GSQ paper [12], not from its own runs: under 3-bit GPTQ the five-benchmark zero-shot average falls from 73.71 to 59.18 for Llama-3.1-8B-Instruct and from 78.99 to 77.01 for Llama-3.1-70B-Instruct (p.1). Perplexity and task accuracy show where degradation appears, not why it differs between settings (p.2).

The claimed fix is an internal account in signal-to-noise terms, where the full-precision (FP) representation is the signal and the deviation of the quantized model from it is the noise (p.2). Three steps:

1. Measure the variation: 76 weight-only PTQ configurations, 5 families, 4 methods, 4 bit-widths, 11 benchmarks, over 800 evaluations (p.2). Finding: W4 mostly preserves performance, W2 mostly breaks it, and W3 is where task type, method and scale separate (p.4, p.10).
2. Show that channel-wise SNR of hidden states orders settings the same way retention does when one factor is varied at a time (Sec. 2.2, p.5).
3. Explain the SNR in two parts: where error enters (source SNR of each linear module, split into magnitude M, signal S and noise N; Sec. 2.3, p.7) and how it accumulates across blocks (noise-to-signal recurrence with a propagation gain; Sec. 2.4, p.9).

The paper stops at explanation. It suggests, without experiments, that objectives should target errors that are exposed by task activations and that propagate, that calibration data should be task-aware, and that mixed-precision allocation should follow amplification rather than local error (p.10).

## Mathematics

### 1. Retention metric (Eq. 3, p.11)

$$\mathrm{Ret}_{\mathrm{acc}} = 100\cdot\frac{\mathrm{Acc}_{\mathrm q}-\mathrm{Acc}_{\mathrm{rand}}}{\mathrm{Acc}_{\mathrm{fp}}-\mathrm{Acc}_{\mathrm{rand}}} \tag{3}$$

- $\mathrm{Acc}_{\mathrm{rand}}$ is fixed by the number of options for multiple-choice tasks (0.25 for four options, 0.5 for two) and taken as approximately zero for open-ended exact-match tasks (p.11; values per benchmark in Supp. Table 3, p.19).
- Aggregation: mean within each task type, then an equal-weight mean of the three task types (p.11, p.18).
- Values above 100 are possible when the quantized model beats FP (Table 1 caption, p.3).
- *Mine*: $\partial\mathrm{Ret}/\partial\mathrm{Acc}_{\mathrm q} = 100/(\mathrm{Acc}_{\mathrm{fp}}-\mathrm{Acc}_{\mathrm{rand}})$, so sampling noise in accuracy is multiplied by the inverse FP margin. With binomial error $\sqrt{p(1-p)/n}$ on $\mathrm{Acc}_{\mathrm q}$, $\mathrm{SE}(\mathrm{Ret}) \approx 100\sqrt{p(1-p)/n}/(\mathrm{Acc}_{\mathrm{fp}}-\mathrm{Acc}_{\mathrm{rand}})$. Two-option tasks (WinoGrande, PIQA, StrategyQA; random baseline 0.50) have the smallest possible margin and are the most exposed. The paper prints neither FP accuracies nor test-set sizes, so this error cannot be computed for any cell.

### 2. SNR of hidden states (Eqs. 4-5, p.12)

With $H^{\mathrm{fp}}_l$, $H^{\mathrm q}_l$ the FP and quantized hidden states at layer $l$ and $\mathcal I$ the valid (non-padding) token positions:

$$\mathrm{SNR}_{l,c} = 10\log_{10}\frac{\sum_{p\in\mathcal I}\big(H^{\mathrm{fp}}_{l,p,c}\big)^2}{\sum_{p\in\mathcal I}\big(H^{\mathrm q}_{l,p,c}-H^{\mathrm{fp}}_{l,p,c}\big)^2} \tag{4}$$

$$\mathrm{SNR}_{\mathrm{global}} = 10\log_{10}\frac{\sum_{l}\sum_{p\in\mathcal I}\sum_{c}\big(H^{\mathrm{fp}}_{l,p,c}\big)^2}{\sum_{l}\sum_{p\in\mathcal I}\sum_{c}\big(H^{\mathrm q}_{l,p,c}-H^{\mathrm{fp}}_{l,p,c}\big)^2} \tag{5}$$

Summaries (p.12): Median ChX is the X-th percentile of $\mathrm{SNR}_{l,c}$ over channels within a layer, then the median over layers, for X in {25, 50, 75, 99}. Global Energy is Eq. (5). The stated reason for reporting both is that one global ratio can be dominated by a few high-energy channels (p.12). Median Ch99 tracks the best-preserved (highest-SNR) channels (p.5).

This SNR is the accumulated one: it compares hidden states of the two complete models, so it contains both newly introduced and propagated error.

### 3. Pairwise agreement (Eq. 6, p.12)

Vary one factor (bit-width, method or scale) with everything else fixed under the same task; scale groups are formed within one model family. A factor with $n$ values gives $n(n-1)/2$ candidate pairs. Pairs with $|\mathrm{Ret}_u-\mathrm{Ret}_v|<1.0$ percentage point are dropped as near ties. With $\mathcal P$ the remaining pairs:

$$\mathrm{Agreement} = \frac{100}{|\mathcal P|}\sum_{(u,v)\in\mathcal P}\mathbf 1\big[(\mathrm{SNR}_u-\mathrm{SNR}_v)(\mathrm{Ret}_u-\mathrm{Ret}_v)>0\big] \tag{6}$$

Significance: one-sided binomial test of $k$ agreeing pairs out of $n=|\mathcal P|$ under $k\sim\mathrm{Binomial}(n,0.5)$; stars mark $p<0.05$, $p<0.01$, $p<0.001$ (p.12).

Assumption (*mine*): the test treats pairs as independent. The six pairs formed from four bit-widths of one model are not independent, because one monotone trend makes all six agree.

### 4. Source SNR and the M + S - N decomposition (Eqs. 1, 7-9, pp.7, 12-13; Eqs. S1-S8, pp.22-23)

Setting: one output channel $c$ of one linear module in block $l$; $w_{l,c}$ is the FP weight row, $\hat w^{(a,b)}_{l,c}$ the row produced by method $a$ at bit-width $b$, $\delta w^{(a,b)}_{l,c}=\hat w^{(a,b)}_{l,c}-w_{l,c}$, and $x_{l,p}$ the **full-precision** input activation at token $p$ (p.12, p.22). I drop the indices $l,c,(a,b)$ below.

Per-token clean response and source error (Eq. S1, p.22):

$$y_p = w^\top x_p, \qquad e_p = \delta w^\top x_p \tag{S1}$$

Empirical second moment of FP activations on task $t$ (Eq. S2, p.22):

$$\Sigma^{(t)}_{x} = \frac{1}{|\mathcal I^{(t)}|}\sum_{p\in\mathcal I^{(t)}} x_p x_p^\top \tag{S2}$$

Energy ratio (Eq. S3, p.22). The paper states that this is exact and needs no assumption on the distribution of the quantization error:

$$\frac{\mathbb E_{p}[y_p^2]}{\mathbb E_{p}[e_p^2]} = \frac{w^\top\Sigma^{(t)}_{x}w}{\delta w^\top\Sigma^{(t)}_{x}\,\delta w} \tag{S3}$$

Trace normalization (Eq. S4, p.22), which cancels in the ratio and is there to put tasks on one activation scale (p.13):

$$\bar\Sigma^{(t)}_{x} = \frac{\Sigma^{(t)}_{x}}{\mathrm{Tr}\big(\Sigma^{(t)}_{x}\big)} \tag{S4}$$

Source SNR (Eq. 7, p.12):

$$\mathrm{SNR}^{\mathrm{source}}_{l,c} = 10\log_{10}\frac{w^\top\bar\Sigma^{(t)}_{x}w}{\delta w^\top\bar\Sigma^{(t)}_{x}\,\delta w} \tag{7}$$

Multiply and divide by the squared norms (Eq. S5, p.22):

$$\frac{w^\top\bar\Sigma w}{\delta w^\top\bar\Sigma\,\delta w} = \frac{\lVert w\rVert_2^2}{\lVert\delta w\rVert_2^2}\cdot\frac{w^\top\bar\Sigma w/\lVert w\rVert_2^2}{\delta w^\top\bar\Sigma\,\delta w/\lVert\delta w\rVert_2^2} \tag{S5}$$

and take $10\log_{10}$ (Eqs. 1 and 8, pp.7, 13; Eq. S6, p.22):

$$\mathrm{SNR}^{\mathrm{source}}_{l,c} = M_{l,c}+S_{l,c}-N_{l,c} \tag{1, 8, S6}$$

$$M_{l,c}=10\log_{10}\frac{\lVert w\rVert_2^2}{\lVert\delta w\rVert_2^2},\qquad S_{l,c}=10\log_{10}\frac{w^\top\bar\Sigma^{(t)}_{x}w}{\lVert w\rVert_2^2},\qquad N_{l,c}=10\log_{10}\frac{\delta w^\top\bar\Sigma^{(t)}_{x}\,\delta w}{\lVert\delta w\rVert_2^2} \tag{9, S7}$$

Meaning given by the paper (p.7, p.13, p.23): M is weight size relative to weight error (larger means smaller relative error); S is task-activation energy along the FP weight direction; N is task-activation energy along the error direction. Larger M and S raise the source SNR, larger N lowers it. By construction M does not depend on the task, and S does not depend on method or bit-width (p.7, p.25).

Implementation without the $d_{\mathrm{in}}\times d_{\mathrm{in}}$ matrix (Eq. S8, p.23): accumulate three sums over tokens,

$$w^\top\bar\Sigma^{(t)}_{x}w=\frac{\sum_{p}(w^\top x_p)^2}{\sum_{p}\lVert x_p\rVert_2^2},\qquad \delta w^\top\bar\Sigma^{(t)}_{x}\,\delta w=\frac{\sum_{p}(\delta w^\top x_p)^2}{\sum_{p}\lVert x_p\rVert_2^2} \tag{S8}$$

Step the paper skips (*mine*): $\mathrm{Tr}(\Sigma)=\frac{1}{|\mathcal I|}\sum_p\lVert x_p\rVert_2^2$, hence $\bar\Sigma=\sum_p x_px_p^\top/\sum_p\lVert x_p\rVert_2^2$, and (S8) follows by sandwiching with $w$ or $\delta w$.

Scope: all seven linear modules of each block (query, key, value and output projections; gate, up and down projections), every output channel (p.13, p.23). Aggregation for Fig. 3: channel median, then median over layers within a module, then median over modules (p.13, p.23).

My derivations on top of the paper (none of this is printed):

- **(a) S and N are Rayleigh quotients of a trace-one matrix.** With $\rho(v)=v^\top\bar\Sigma v/\lVert v\rVert^2$, $S=10\log_{10}\rho(w)$ and $N=10\log_{10}\rho(\delta w)$. Since $\bar\Sigma\succeq0$ and its eigenvalues sum to 1, $\rho(v)\in[\lambda_{\min},\lambda_{\max}]\subset[0,1]$, so $S,N\le 0$ dB always. That matches the rendered negative axes in Fig. 3 (p.6).
- **(b) Activation-blind baseline.** For a direction $v$ uniform on the sphere, $\mathbb E[\rho(v)]=\mathrm{Tr}(\bar\Sigma)/d_{\mathrm{in}}=1/d_{\mathrm{in}}$, whatever the anisotropy of $\bar\Sigma$. For rounding error with independent, equal-variance coordinates the same holds: $\mathbb E[\delta w^\top\bar\Sigma\delta w]=\sigma_\delta^2\,\mathrm{Tr}(\bar\Sigma)$ and $\mathbb E\lVert\delta w\rVert^2=d_{\mathrm{in}}\sigma_\delta^2$. So an error that ignores the activations has $N\approx-10\log_{10}d_{\mathrm{in}}$ (for example -36.1 dB at $d_{\mathrm{in}}=4096$). $N+10\log_{10}d_{\mathrm{in}}$ is then an alignment excess: positive when error sits in high-energy activation directions, negative when it has been steered into low-energy ones. The paper reports raw N and does not normalize by width.
- **(c) Width confound.** Because of (b), both S and N shift by $-10\log_{10}$ of the input width when width grows. Any comparison of S or N across model sizes (Fig. 3d) mixes this dimensional shift with a real change in alignment. Only $S-N$, which is the part that enters the SNR, is free of it.
- **(d) Source SNR is the relative layer-wise reconstruction error on FP inputs.** With $X=[x_p]$, $\mathrm{SNR}^{\mathrm{source}}=10\log_{10}\big(\lVert X^\top w\rVert^2/\lVert X^\top\delta w\rVert^2\big)$, and $M-N=10\log_{10}\big(\lVert w\rVert^2/\delta w^\top\bar\Sigma\delta w\big)$. The denominator is the quantity that GPTQ-type methods minimise per row, $\lVert\delta w^\top X\rVert^2$ (see `GPTQ.md`, Eq. 1), except that here $X$ is task data from the FP model rather than calibration data from the partly quantized model. So $\mathrm{SNR}^{\mathrm{source}}=S+(M-N)$ with S fixed by the model and task, and a reconstruction-based quantizer trades M against N to raise $M-N$.
- **(e) Six dB per bit for M.** For a uniform quantizer with $2^b$ levels over $[-c\sigma,c\sigma]$ and negligible clipping, the step is $\Delta=2c\sigma/2^b$ and the rounding noise power is $\Delta^2/12$, so $\sigma^2/(\Delta^2/12)=3\cdot4^b/c^2$, i.e. $M\approx6.02\,b+4.77-20\log_{10}c$ dB. This predicts 36.1 dB between W2 and W8 for fixed $c$, and about 10.8 dB at $b=3$, $c=4$. Fig. 3a's M axis spans 0 to 50 dB and Fig. 3d's M axis spans 11.0 to 11.5 dB for GPTQ-W3 (printed axis ticks, p.6), which is the right order.
- **(f) RTN is the M-optimal point of a fixed grid.** Rounding each weight to its nearest grid point minimises $\lVert\delta w\rVert$ over that grid, so on a shared grid $M_{\mathrm{RTN}}\ge M_{\mathrm{GPTQ}}$ must hold: error compensation moves weights away from their nearest grid points and can only lower M. A method can beat RTN on M only by using a different grid (clipping, scale search, smaller groups, outliers kept in high precision).

### 5. Cross-layer decomposition and recurrence (Eqs. 2, 10-19, pp.9, 13-14; Eqs. S9-S19, pp.25-26)

Notation (Sec. 4.4, p.13; Supp. D.1, p.25; the NSR symbols are tabulated in Supp. Table 6, p.27): $H^{\mathrm{fp}}_l$, $H^{\mathrm q}_l$ are the hidden states entering block $l$ in the FP and quantized models; $F^{\mathrm{fp}}_l$, $F^{\mathrm q}_l$ are the FP and quantized block functions.

Output error of block $l$ (Eq. 10, p.13; Eq. S9, p.25):

$$T_l = F^{\mathrm q}_l(H^{\mathrm q}_l)-F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l) \tag{10}$$

Exact three-way split (Eq. 11, p.13; Eqs. S10-S11, p.25):

$$T_l = \underbrace{F^{\mathrm{fp}}_l(H^{\mathrm q}_l)-F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)}_{P_l\ \text{(propagated)}}+\underbrace{F^{\mathrm q}_l(H^{\mathrm{fp}}_l)-F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)}_{C_l\ \text{(source)}}+\underbrace{F^{\mathrm q}_l(H^{\mathrm q}_l)-F^{\mathrm{fp}}_l(H^{\mathrm q}_l)-F^{\mathrm q}_l(H^{\mathrm{fp}}_l)+F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)}_{I_l\ \text{(interaction)}} \tag{11}$$

$P_l$ passes the already-perturbed input through the FP block; $C_l$ passes the clean input through the quantized block; $I_l$ is what is left when both are present (p.13, p.26). Check (*mine*): adding the three brackets cancels $F^{\mathrm{fp}}_l(H^{\mathrm q}_l)$ and $F^{\mathrm q}_l(H^{\mathrm{fp}}_l)$ and leaves $T_l$.

Noise-to-signal ratios (Eqs. 12-13, p.14; Eqs. S12-S13, p.26). $R_l$ is normalized by the FP energy at the block input; $R_{l+1}$ and the three components by the FP energy at the block output:

$$R_l=\frac{\lVert H^{\mathrm q}_l-H^{\mathrm{fp}}_l\rVert_F^2}{\lVert H^{\mathrm{fp}}_l\rVert_F^2},\qquad R_{l+1}=\frac{\lVert T_l\rVert_F^2}{\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2} \tag{12}$$

$$R^{\mathrm{prop}}_l=\frac{\lVert P_l\rVert_F^2}{\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2},\qquad Q_l=\frac{\lVert C_l\rVert_F^2}{\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2},\qquad R^{I}_l=\frac{\lVert I_l\rVert_F^2}{\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2} \tag{13}$$

Propagation gain, defined for blocks after the first, $l=1,\dots,L-1$ (Eq. 14, p.14), or equivalently for $R_l>0$ (Eq. S14, p.26):

$$G_l=\frac{R^{\mathrm{prop}}_l}{R_l}=\frac{\lVert F^{\mathrm{fp}}_l(H^{\mathrm q}_l)-F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2/\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2}{\lVert H^{\mathrm q}_l-H^{\mathrm{fp}}_l\rVert_F^2/\lVert H^{\mathrm{fp}}_l\rVert_F^2} \tag{14}$$

$G_l>1$ is read as amplification, $G_l<1$ as attenuation, $G_l\approx1$ as pass-through (p.9, p.14).

Norm expansion (Eq. 15, p.14; Eq. S15, p.26):

$$\lVert T_l\rVert_F^2=\lVert P_l\rVert_F^2+\lVert C_l\rVert_F^2+\lVert I_l\rVert_F^2+2\langle P_l,C_l\rangle+2\langle P_l,I_l\rangle+2\langle C_l,I_l\rangle \tag{15}$$

Dividing by $\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2$ and using $R^{\mathrm{prop}}_l=G_lR_l$ gives the exact relation (Eqs. 16-17, p.14; Eqs. S16-S17, p.26):

$$R_{l+1}=G_lR_l+Q_l+D_l,\qquad D_l=\frac{\lVert I_l\rVert_F^2+2\langle P_l,C_l\rangle+2\langle P_l,I_l\rangle+2\langle C_l,I_l\rangle}{\lVert F^{\mathrm{fp}}_l(H^{\mathrm{fp}}_l)\rVert_F^2} \tag{16, 17}$$

$D_l$ can be negative because of the signed overlaps, which is why the share plot uses $R^I_l$ instead (p.14, p.26).

Reduced recurrence, dropping $D_l$ (Eq. 2, p.9; Eq. 18, p.14; Eq. S18, p.26). Both models receive the same input, so $R_0=0$ and $\widehat R_1=Q_0$ (p.26):

$$\widehat R_{l+1}=G_l\widehat R_l+Q_l,\qquad \widehat R_0=0 \tag{18}$$

Unrolled to the last block (Eq. 19, p.14; Eq. S19, p.26 writes the $l=L-1$ term separately):

$$\widehat R_L=\sum_{l=0}^{L-1}\Big(\prod_{j=l+1}^{L-1}G_j\Big)Q_l \tag{19}$$

Each source term is scaled by the gains of all later blocks (p.14, p.26).

Filled-in steps and extensions (*mine*):

- **Unrolling.** $\widehat R_1=Q_0$, $\widehat R_2=G_1Q_0+Q_1$, $\widehat R_3=G_2G_1Q_0+G_2Q_1+Q_2$, and by induction Eq. (19) with the empty product equal to 1 for $l=L-1$. Eq. (18) indexes from $l=0$ although $G_0$ is undefined ($R_0=0$); this is harmless because $G_0\widehat R_0=0$, and (S18) starts at $l=1$.
- **Exact version.** Unrolling Eq. (16) the same way gives $R_L=\sum_{l=0}^{L-1}\big(\prod_{j>l}G_j\big)(Q_l+D_l)$, so the reconstruction error is $R_L-\widehat R_L=\sum_l\big(\prod_{j>l}G_j\big)D_l$.
- **What Eq. (16) asserts.** It is an identity, because $G_l$ is defined as $R^{\mathrm{prop}}_l/R_l$ from the same forward passes. The only empirical content of the reduced recurrence is that $D_l$ is small. Writing $D_l=R^I_l+2\cos(P_l,C_l)\sqrt{R^{\mathrm{prop}}_lQ_l}+2\cos(P_l,I_l)\sqrt{R^{\mathrm{prop}}_lR^I_l}+2\cos(C_l,I_l)\sqrt{Q_lR^I_l}$ (Cauchy-Schwarz form), a good fit means the propagated and source errors are close to orthogonal in the Frobenius inner product and the interaction energy is small. When $R^{\mathrm{prop}}_l\gg Q_l$ the term $2\sqrt{R^{\mathrm{prop}}_lQ_l}$ is much larger than $Q_l$ itself, so even a modest cosine would swamp the source term.
- **Linear toy case.** For $F^{\mathrm{fp}}(H)=WH$, $F^{\mathrm q}(H)=(W+\delta W)H$ and $\varepsilon=H^{\mathrm q}-H^{\mathrm{fp}}$: $P=W\varepsilon$, $C=\delta W\,H^{\mathrm{fp}}$, $I=\delta W\,\varepsilon$. The interaction is second order (weight error times input error).
- **What G measures.** Exactly, $G_l=a_l/g_l$ with $a_l=\lVert P_l\rVert_F^2/\lVert H^{\mathrm q}_l-H^{\mathrm{fp}}_l\rVert_F^2$ (absolute error gain of the FP block) and $g_l=\lVert H^{\mathrm{fp}}_{l+1}\rVert_F^2/\lVert H^{\mathrm{fp}}_l\rVert_F^2$ (signal energy growth). For a residual block $F(H)=H+f(H)$, $P_l=(I+J_f)\varepsilon_l+O(\lVert\varepsilon_l\rVert^2)$, so the skip path alone gives $a_l\approx1$. $G_l<1$ can therefore mean nothing more than that the residual-stream norm grew; it does not require the block to shrink the error.
- **Regimes.** For constant $G$ and $Q$: $R_L=Q(G^L-1)/(G-1)$, which is $LQ$ at $G=1$, saturates at $Q/(1-G)$ for $G<1$ and grows geometrically for $G>1$. Sustained gains slightly above 1 over many blocks matter more than one isolated spike.
- **Layer weight.** $\partial\widehat R_L/\partial Q_l=\prod_{j>l}G_j$ is a per-block sensitivity of the final accumulated NSR to new error at block $l$. The paper does not compute or use it.
- **Two different sources.** The source SNR of Sec. 4.3 is per linear module with FP module inputs. $Q_l$ of Sec. 4.4 is per block with FP block input, so inside the block the later modules already see the errors of earlier ones. The paper does not relate the two.
- **Two different statistics.** The recurrence holds for the global Frobenius ratios used in Fig. 4a-c. Panels d and e report channel-median NSR (p.14), which is not additive, so Eq. (16) does not apply to them.

## Algorithm

There is no algorithm box. The analysis procedure, reconstructed from Secs. 4.1-4.4 (pp.11-14) and Supp. A, C.1, D.1 (pp.18, 22-23, 25-26):

```
# 0. Paired models (COSQuant; quantizer and calibration settings are not given in the PDF)
for model in the 10 FP models:
    for (method, bits) in coverage(model):     # GPTQ: W8,W4,W3,W2 on all ten; RTN/AWQ/SPQR: W4,W3 on six
        Q[model,method,bits] = quantize_weights_only(model, method, bits)

# 1. Retention (Eq. 3)
for each config, each benchmark: Ret = 100*(Acc_q - Acc_rand)/(Acc_fp - Acc_rand)
type_score = mean over benchmarks of the task type; overall = mean of the 3 type scores

# 2. Accumulated SNR (Eqs. 4-5), per input set t in {WikiText-2, HellaSwag, GSM8K}
run FP and quantized model on identical tokenized inputs and attention mask
for each layer l, channel c: accumulate sum_p Hfp^2 and sum_p (Hq - Hfp)^2 over non-padding tokens
Median ChX   = median_l( percentile_X over c of SNR[l,c] ),  X in {25,50,75,99}
GlobalEnergy = 10*log10( total signal energy / total error energy )

# 3. Pairwise agreement (Eq. 6)
for factor in {bit-width, method, scale}:
    for each group with the other factors and the task fixed (scale: within one family):
        for each pair (u,v): drop if |Ret_u - Ret_v| < 1.0
                             agree if sign(SNR_u - SNR_v) == sign(Ret_u - Ret_v)
    one-sided binomial test of k agreeing pairs out of n against 0.5

# 4. Source SNR (Eqs. 7-9, S8); FP activations only, no quantized forward pass
for each block l, each of the 7 linear modules, each token p with FP module input x:
    A[c] += (w_c . x)^2 ;  B[c] += (dw_c . x)^2 ;  E += |x|^2
M[c] = 10log10(|w_c|^2/|dw_c|^2)
S[c] = 10log10((A[c]/E)/|w_c|^2) ;  N[c] = 10log10((B[c]/E)/|dw_c|^2) ;  SNRsrc[c] = M[c]+S[c]-N[c]
summary: median over channels -> median over layers (per module) -> median over modules

# 5. Source-propagation analysis (Eqs. 10-19); Qwen3 0.6B-14B, GPTQ-W3
Hfp = Hq = embedding output                       # R_0 = 0
for l in 0..L-1:
    a = Ffp_l(Hfp); b = Ffp_l(Hq); c = Fq_l(Hfp); d = Fq_l(Hq)
    P = b-a ; C = c-a ; I = d-b-c+a ; T = d-a
    Rprop = |P|^2/|a|^2 ; Q = |C|^2/|a|^2 ; RI = |I|^2/|a|^2 ; Rnext = |T|^2/|a|^2
    G = Rprop / R            (l >= 1)
    Rhat_next = G*Rhat + Q   (Rhat_1 = Q_0)
    Hfp, Hq, R = a, d, Rnext
shares (Fig. 4a): per-layer shares of Rprop, Q, RI -> mean within early/middle/late thirds -> renormalize
fit (Fig. 4c): log-scale R^2 and Spearman between Rhat_l and R_l
```

Cost, memory, calibration cost: **not reported** for any step. The only implementation remark is that step 4 avoids storing a $d_{\mathrm{in}}\times d_{\mathrm{in}}$ second-moment matrix (p.23). My counts: step 4 needs one FP forward pass with hooks plus two matrix products per module per batch ($WX$ and $\delta W X$); step 5 needs four block evaluations per block instead of two and both versions of each block in memory.

## Experimental setup

| Item | What the PDF says | Where |
|---|---|---|
| Models | Llama-2-7B, Llama-2-13B, Llama-3-8B, Mistral-7B, Qwen2.5-7B, Qwen3-0.6B / 1.7B / 4B / 8B / 14B: 10 FP models, 5 families | p.11; Supp. Table 1, p.18 |
| Methods | RTN, GPTQ, AWQ, SPQR (the paper's spelling of SpQR) | p.11 |
| Bit-widths and coverage | GPTQ at W8, W4, W3, W2 on all ten models; RTN, AWQ, SPQR at W4 and W3 on six models (Llama-2-7B, Llama-2-13B, Llama-3-8B, Qwen2.5-7B, Qwen3-8B, Qwen3-14B). 40 + 36 = 76 configurations | Supp. A.1 and Supp. Table 2, p.18 |
| Tensors quantized | Weights only; activations stay in high precision. The seven linear modules of every block (q, k, v, o, gate, up, down) are the quantized modules. KV cache is not mentioned. Embeddings and output head are not mentioned | p.1; p.13; p.23 |
| Granularity, grid, clipping | **Not stated**: per-channel or group size, symmetric or asymmetric, scale or clipping rule, GPTQ damping and ordering, AWQ search grid, SPQR outlier rate, statistic bits and group sizes | - |
| Effective bits | **Not stated**. Bit-widths are nominal labels (W4, W3). No average-bits figure for SPQR or for any grouped format | - |
| Calibration data | **Not stated**: no dataset, sample count or sequence length. The toolkit is said to include calibration data preparation | p.11 |
| Baseline numbers | All four methods were run by the authors through one COSQuant weight-only pipeline; no numbers are copied from other papers, apart from the GSQ example in the introduction | p.2; p.11; p.1 |
| Benchmarks | 11: WinoGrande, HellaSwag, ARC-Easy, PIQA, SocialIQA (commonsense); TriviaQA, MMLU (knowledge); ARC-Challenge, StrategyQA, MathQA, GSM8K (reasoning). Qwen3 scale analysis uses nine (drops PIQA and SocialIQA) | p.11; Supp. A.2, p.18; Supp. Table 3, p.19 |
| Evaluation protocol | Format, metric and random baseline per benchmark are given. Harness, prompt templates, few-shot counts and test-set sizes are not stated | Supp. Table 3, p.19 |
| SNR inputs | WikiText-2, HellaSwag, GSM8K; 128 examples each, maximum length 1024, seed 42; energies over non-padding tokens | Supp. A.3, p.18; Supp. Table 4, p.19 |
| Configurations in the source-SNR analysis | 67 of the 76: the Qwen3 models below 8B are analysed only at GPTQ-W3. Whether Fig. 2 uses the same 67 is not stated | Supp. C.3, p.25 |
| Hardware, runtime | **Not stated** | - |

Supp. Table 3 (p.19), benchmarks:

| Benchmark | Task type | Format | Metric | Random baseline |
|---|---|---|---|---|
| WinoGrande | Commonsense reasoning | MC (2) | Acc | 0.50 |
| HellaSwag | Commonsense reasoning | MC (4) | Acc | 0.25 |
| ARC-Easy | Commonsense reasoning | MC (4) | Acc | 0.25 |
| PIQA | Commonsense reasoning | MC (2) | Acc | 0.50 |
| SocialIQA | Commonsense reasoning | MC (3) | Acc | 0.33 |
| TriviaQA | Knowledge-intensive | Gen | EM | ≈ 0 |
| MMLU | Knowledge-intensive | MC (4) | Acc | 0.25 |
| ARC-Challenge | Reasoning | MC (4) | Acc | 0.25 |
| StrategyQA | Reasoning | MC (2) | Acc | 0.50 |
| MathQA | Reasoning | MC (5) | Acc | 0.20 |
| GSM8K | Reasoning | Gen | EM | ≈ 0 |

Supp. Table 4 (p.19), inputs for the SNR analyses:

| Task | Split | Input sequence | Examples / sequences |
|---|---|---|---|
| WikiText-2 | Test | Contiguous 1024-token blocks from the concatenated test text | 128 / 128 |
| HellaSwag | Validation | Context concatenated with each candidate ending | 128 / 512 |
| GSM8K | Test | Fixed five-shot CoT prefix, test question and answer cue | 128 / 128 |

WikiText-2 needs no sampling; HellaSwag and GSM8K are shuffled with the fixed seed before selection; each HellaSwag context-ending pair is processed as its own sequence (p.18).

Count check (*mine*): 64 configurations on 11 benchmarks plus the 12 small-Qwen3 configurations on 9 benchmarks is 812 quantized evaluations, consistent with the stated figure of over 800 (p.2).

## Results

### Table 1a (p.3): retention by method, de-randomized, percent

Overall is the mean of the three task types; W4→W3 is the drop in percentage points; the last three columns are W3 retention by task type.

| Model | Method | W4 | W3 | W4→W3 | W3 Comm. | W3 Know. | W3 Reas. |
|---|---|---|---|---|---|---|---|
| Llama-2-7B | RTN | 95.1 | 60.0 | 35.1 | 82.0 | 44.3 | 53.7 |
| Llama-2-7B | AWQ | 92.8 | 72.6 | 20.2 | 89.5 | 67.5 | 60.9 |
| Llama-2-7B | GPTQ | 94.3 | 81.6 | 12.7 | 93.8 | 74.6 | 76.4 |
| Llama-2-7B | SPQR | 94.9 | 89.2 | 5.7 | 95.2 | 85.2 | 87.2 |
| Llama-2-13B | RTN | 95.1 | 75.7 | 19.4 | 88.6 | 77.1 | 61.5 |
| Llama-2-13B | AWQ | 90.1 | 83.5 | 6.6 | 91.8 | 86.8 | 71.9 |
| Llama-2-13B | GPTQ | 96.5 | 87.3 | 9.2 | 95.5 | 85.5 | 80.8 |
| Llama-2-13B | SPQR | 97.5 | 91.6 | 5.9 | 97.6 | 93.7 | 83.5 |
| Llama-3-8B | RTN | 91.6 | 39.3 | 52.3 | 60.2 | 33.5 | 24.1 |
| Llama-3-8B | AWQ | 90.3 | 73.4 | 16.9 | 84.9 | 71.2 | 64.2 |
| Llama-3-8B | GPTQ | 93.6 | 67.5 | 26.1 | 84.7 | 57.9 | 59.8 |
| Llama-3-8B | SPQR | 98.1 | 88.5 | 9.6 | 93.6 | 85.5 | 86.4 |
| Qwen2.5-7B | RTN | 94.2 | 40.0 | 54.2 | 48.5 | 40.0 | 31.6 |
| Qwen2.5-7B | AWQ | 86.7 | 83.9 | 2.8 | 88.5 | 83.0 | 80.1 |
| Qwen2.5-7B | GPTQ | 96.5 | 82.3 | 14.2 | 90.2 | 83.4 | 73.3 |
| Qwen2.5-7B | SPQR | 97.1 | 91.6 | 5.5 | 96.1 | 90.6 | 88.2 |
| Qwen3-8B | RTN | 92.5 | 37.9 | 54.6 | 58.1 | 32.3 | 23.3 |
| Qwen3-8B | AWQ | 95.2 | 82.7 | 12.5 | 89.9 | 78.9 | 79.3 |
| Qwen3-8B | GPTQ | 97.4 | 83.3 | 14.1 | 91.5 | 79.0 | 79.5 |
| Qwen3-8B | SPQR | 97.3 | 91.2 | 6.1 | 97.1 | 89.0 | 87.6 |
| Qwen3-14B | RTN | 96.9 | 64.0 | 32.9 | 78.4 | 58.9 | 54.7 |
| Qwen3-14B | AWQ | 96.1 | 87.1 | 9.0 | 93.7 | 84.8 | 82.8 |
| Qwen3-14B | GPTQ | 98.1 | 90.8 | 7.3 | 95.5 | 87.6 | 89.1 |
| Qwen3-14B | SPQR | 98.7 | 94.5 | 4.2 | 97.4 | 92.3 | 93.9 |
| Mistral-7B | GPTQ | 97.4 | 89.1 | 8.3 | 96.4 | 84.9 | 86.1 |

### Table 1b (p.3): Qwen3 under GPTQ, retention by bit-width

| Bit-width | Metric | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|---|---|
| W8 | Overall | 100.7 | 100.8 | 100.1 | 100.2 | 100.1 |
| W4 | Overall | 70.8 | 80.7 | 95.4 | 95.9 | 98.1 |
| W3 | Overall | 30.6 | 44.2 | 72.4 | 81.2 | 87.9 |
| W3 | Commonsense | 55.3 | 70.2 | 85.2 | 89.5 | 93.7 |
| W3 | Knowledge | 15.5 | 39.0 | 66.3 | 77.4 | 83.6 |
| W3 | Reasoning | 20.9 | 23.5 | 65.7 | 76.5 | 86.4 |
| W2 | Overall | 6.3 | 3.6 | 2.5 | 2.2 | 8.4 |

### What the paper concludes from Table 1 and Fig. 1 (p.4)

- Task type: from FP16 to W4 all three task types are largely preserved; at W3 commonsense retains clearly more than knowledge and reasoning; at W2 everything degrades and knowledge and reasoning approach collapse (Fig. 1a; medians over the 7B-14B models and all methods, shaded band is the 25th-75th percentile range).
- Method: median W4-to-W3 drop is 43.7 points for RTN, 10.8 for AWQ, 12.7 for GPTQ and 5.9 for SPQR (Fig. 1b, printed labels, and p.4).
- Scale: smaller Qwen3 models degrade earlier; the 8B and 14B models stay more stable at W4 and W3; the scale advantage is gone at W2 (Fig. 1c, Table 1b).

Derived from the printed tables (*my arithmetic*):

| Method (six models with all four methods) | W4 mean | W4 range | W3 mean | W3 range | W3 Comm. mean | W3 Know. mean | W3 Reas. mean |
|---|---|---|---|---|---|---|---|
| RTN | 94.23 | 91.6-96.9 | 52.82 | 37.9-75.7 | 69.30 | 47.68 | 41.48 |
| AWQ | 91.87 | 86.7-96.1 | 80.53 | 72.6-87.1 | 89.72 | 78.70 | 73.20 |
| GPTQ | 96.07 | 93.6-98.1 | 82.13 | 67.5-90.8 | 91.87 | 78.00 | 76.48 |
| SPQR | 97.27 | 94.9-98.7 | 91.10 | 88.5-94.5 | 96.17 | 89.38 | 87.80 |

- Commonsense is the best-retained task type at W3 in 25 of 25 rows of Table 1a. Knowledge is below reasoning in 10 of 25 rows, so the order of those two is not stable.
- SPQR has the highest W3 retention on all six models. At W4 it is highest on four; RTN is ahead on Llama-2-7B (95.1 vs 94.9) and GPTQ on Qwen3-8B (97.4 vs 97.3).
- GPTQ beats AWQ at W3 on four of six models (Llama-2-7B, Llama-2-13B, Qwen3-8B, Qwen3-14B); AWQ beats GPTQ on Llama-3-8B (73.4 vs 67.5) and Qwen2.5-7B (83.9 vs 82.3).
- **AWQ is below RTN at W4 on five of six models** (92.8 vs 95.1, 90.1 vs 95.1, 90.3 vs 91.6, 86.7 vs 94.2, 96.1 vs 96.9; the exception is Qwen3-8B, 95.2 vs 92.5). The paper does not comment on this. The Qwen2.5-7B value of 86.7 is disputed (Consistency check 3), but the alternative of about 93.3 is still below RTN's 94.2.
- The W4-to-W3 drop rewards a weak W4. AWQ's median drop (10.8) is smaller than GPTQ's (12.7) although GPTQ's mean retention is higher at both W4 and W3.
- 4-bit GPTQ is not safe for the small Qwen3 models: 70.8 and 80.7 at 0.6B and 1.7B against 95.4 to 98.1 from 4B up (Table 1b). Fig. 1a's W4 statement is restricted to 7B-14B models.
- W2 retention is not monotone in scale: 6.3, 3.6, 2.5, 2.2, 8.4.
- The Fig. 1b medians reproduce from the Table 1a column: RTN 43.7, AWQ 10.75, GPTQ 12.7, SPQR 5.8 (printed 5.9; rounding). The GPTQ median equals 12.7 only when Mistral-7B is included, so GPTQ's box summarizes seven models and the others six (with six it would be 13.4). The rendered figure agrees: the GPTQ column carries a seventh marker, the Mistral cross, near 8.3.
- The W3 medians drawn in Fig. 1a (*plot reading by eye*: about 91.5, 83 and 79.5 for commonsense, knowledge and reasoning) equal the medians over all 25 rows of Table 1a (91.5, 83.0 and 79.3, *my arithmetic*), and the W4 medians (by eye about 98, 95 and 94) equal the 25-row medians recomputed from the Supp. Fig. 1 cells (97.9, 95.1 and 94.3). So the W4 and W3 points pool all four methods and Mistral-7B, as the caption says, while W8 and W2 can only contain GPTQ (Supp. Table 2).

### Fig. 2b (p.5): agreement between SNR ordering and retention ordering, percent

| Factor varied | n valid pairs | Median Ch25 | Median Ch50 | Median Ch75 | Median Ch99 | Global Energy |
|---|---|---|---|---|---|---|
| Bit-width only | 177 | `98.3***` | `98.3***` | `98.3***` | `98.3***` | `98.3***` |
| Method only | 189 | `88.4***` | `89.4***` | `88.9***` | `88.9***` | `86.8***` |
| Scale only | 65 | `87.7***` | `89.2***` | `89.2***` | `67.7**` | `47.7` |

- Paper's reading (p.5): bit-width comparisons agree almost always; method comparisons agree 86.8% to 89.4%; scale comparisons agree 87.7%-89.2% with typical-channel summaries, 67.7% with Median Ch99 and 47.7% with Global Energy. This is the stated reason for using typical-channel (median) summaries in the rest of the paper.
- Implied counts (*my arithmetic*): 174 of 177; 167, 169, 168, 168, 164 of 189; 57, 58, 58, 44, 31 of 65. Exact one-sided binomial p-values are about 3e-3 for 44 of 65 and 0.69 for 31 of 65, and below 1e-9 for all others, consistent with the printed stars.
- The paper does not give the number of candidate pairs, the tasks used, or how retention is defined for the WikiText-2 input (Eq. 3 covers accuracy-based tasks only). *My reconstruction*: with the 67 configurations of the source-SNR analysis and the three input sets, the candidate counts are 180, 216 and 87, which fits n = 177, 189 and 65 after near-tie filtering. With all 76 configurations they would be 234, 216 and 168. Unverified. One constraint can be checked (*mine*): if one overall retention value per configuration were paired with the SNR of each of the three inputs, every pair would be kept or dropped for all three inputs together and n would be a multiple of 3. 177 and 189 are; 65 is not. So for the scale comparisons either retention is input-specific or the pair sets differ between inputs, and the paper says neither. The subscript in $\mathrm{Ret}_{\mathrm{acc}}$ hints at a second, non-accuracy retention for WikiText-2 that is never defined.
- The task factor is not part of this test; the paper handles it only through Fig. 3c (p.5).

### Source SNR decomposition (Fig. 3, p.6; text p.7; Supp. Fig. 3, p.24; Supp. C.2, p.23)

No values are printed; the bullets give the paper's prose, plus printed axis ranges. Plot readings from the verification pass follow the bullets.

- **Bit-width (Fig. 3a, GPTQ; columns Llama3-8B, Qwen3-8B, Qwen3-14B)**: M falls steadily from W8 to W2 and the source SNR follows; N changes only slightly; S is constant by construction (p.7). M and SNR axes span 0 to 50 dB.
- **Method (Fig. 3b, W3)**: SPQR has the highest source SNR, from both higher M and lower N. AWQ has a competitive M but a larger N. GPTQ is limited mainly by a lower M. RTN has low M and high N (p.7). *Visual reading, not stated in the prose*: in both Fig. 3b and Supp. Fig. 3b the M bars order as RTN lowest, GPTQ slightly above it, AWQ and SPQR clearly higher; the N bars order as RTN and AWQ highest (close together), GPTQ clearly lower, SPQR lowest. So GPTQ's gain over RTN is almost all in N and AWQ's almost all in M. If that reading is right, then by derivation (f) RTN and GPTQ are not on the same grid here, and the RTN row is not a same-grid baseline. The plot readings below confirm the ordering of the bars.
- **Task (Fig. 3c, GPTQ-W3)**: M is identical across tasks; GSM8K has the lowest source SNR of the three, mainly through a larger N (p.7). The SNR axis in this panel spans 10 to 16 dB.
- **Scale (Fig. 3d, Qwen3, GPTQ-W3)**: M rises from the smallest to the mid-size models and then declines slightly; S and N both tend to fall with scale; the net source SNR is higher for larger models but not monotone (p.7). Printed axis ranges: M 11.0 to 11.5 dB, S and N -32 to -42 dB, SNR 13.5 to 15.5 dB. All five points of each panel lie inside these axes, so the scale effect on M is under 0.5 dB and on source SNR under 2 dB (plot reading: 0.31 dB and 1.12 dB).
- **Error bars**: points are group means with standard errors (Fig. 3 caption, p.6). The caption does not define the groups. *My inference*: they are the three input sets, because the task-independent M shows no visible bar in Fig. 3d while N and SNR do. The plot readings confirm it: each GPTQ source-SNR bar of Fig. 3b equals the mean of the three per-input bars of Fig. 3c for the same model (14.16 vs 14.21, 14.49 vs 14.53, 14.90 vs 14.93 dB), and the standard error of those three values (0.18, 0.32, 0.39 dB, *my arithmetic*) matches the drawn bars. Fig. 3c itself has one bar per input and no error bars. So every standard error in Fig. 3a, b and d is over n = 3 inputs.
- **Module-wise (Supp. Fig. 3; panels a-c use Llama-2-7B, Llama-3-8B, Qwen2.5-7B, Qwen3-8B)**: lower bits reduce M in every module, S is unchanged, N moves slightly; methods differ in M and N in all seven modules; task changes S and N only; scale changes all three. The paper concludes that no single module drives the results (p.23). Per the caption (p.24), panels a and b are averaged over the three inputs, lines are medians over the four models with their range shaded, and panel d shows each Qwen3 model averaged over the three inputs. *Visual reading*: the down projection has the lowest S and N in every panel, which is what derivation (b) predicts for the module with the widest input. *Plot reading by eye, panel d*: the source-SNR gap between the two small and the three large Qwen3 models is about 1 to 2 dB in the Q, K and V projections and under about 1.2 dB in O. In gate, up and down the five curves overlap with no size ordering (0.6B sits within about 0.4 dB of 8B and 14B; 1.7B is lowest in up and down but second highest in gate). So the scale effect on source SNR is carried by the attention projections, and the module median hides that.

**Plot readings, Fig. 3b** (W3; dB; Llama3-8B / Qwen3-8B / Qwen3-14B; pixel analysis, not printed in the paper):

| Term | RTN | AWQ | GPTQ | SPQR |
|---|---|---|---|---|
| M | 11.10 / 10.99 / 10.99 | 13.28 / 13.16 / 13.24 | 11.61 / 11.36 / 11.36 | 13.24 / 12.91 / 12.87 |
| S | -36.07 / -36.55 / -37.32 | same | same | same |
| N | -36.55 / -37.07 / -37.80 | -37.07 / -38.28 / -38.91 | -39.43 / -41.09 / -41.72 | -40.42 / -42.82 / -43.56 |
| Source SNR | 11.24 / 11.02 / 11.28 | 13.79 / 14.57 / 14.75 | 14.16 / 14.49 / 14.90 | 16.67 / 17.37 / 17.74 |

**Plot readings, Fig. 3c** (GPTQ-W3; dB; M is 11.66, 11.39, 11.37 for the three models):

| Model | Term | GSM8K | HellaSwag | WikiText-2 |
|---|---|---|---|---|
| Llama3-8B | S | -36.32 | -36.00 | -36.06 |
| Llama3-8B | N | -39.12 | -39.49 | -39.73 |
| Llama3-8B | Source SNR | 13.85 | 14.44 | 14.34 |
| Qwen3-8B | S | -36.51 | -36.65 | -36.57 |
| Qwen3-8B | N | -40.23 | -41.68 | -41.50 |
| Qwen3-8B | Source SNR | 13.90 | 14.72 | 14.97 |
| Qwen3-14B | S | -37.31 | -37.41 | -37.41 |
| Qwen3-14B | N | -40.69 | -42.17 | -42.46 |
| Qwen3-14B | Source SNR | 14.17 | 15.16 | 15.45 |

**Plot readings, Fig. 3d** (Qwen3, GPTQ-W3; dB):

| Term | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| M | 11.13 | 11.36 | 11.44 | 11.42 | 11.41 |
| S | -32.75 | -34.59 | -35.22 | -36.60 | -37.40 |
| N | -36.48 | -38.17 | -39.91 | -41.16 | -41.79 |
| Source SNR | 14.15 | 13.83 | 14.89 | 14.56 | 14.95 |
| M + S - N (*my arithmetic*) | 14.86 | 14.94 | 16.13 | 15.98 | 15.80 |

What the readings add (*mine*):

- **RTN vs GPTQ.** GPTQ's M is 0.37 to 0.51 dB above RTN's in all three models, and its N is 2.9 to 4.0 dB lower. AWQ's M is about 2.2 dB above RTN's, its N only 0.5 to 1.2 dB lower. This is the ordering the first-pass visual reading described, so the different-grid inference from derivation (f) stands.
- **AWQ has the highest M of the four methods** in all three models (0.04 to 0.37 dB above SPQR). SPQR's 2.8 to 3.0 dB lead over AWQ in source SNR therefore comes entirely from N (about 3.4 to 4.6 dB lower). The paper's sentence that SPQR's advantage comes from both a higher M and a lower N (p.7) holds against RTN and GPTQ, not against AWQ.
- **AWQ and GPTQ are tied on source SNR**: GPTQ minus AWQ is +0.37, -0.08 and +0.15 dB. W3 retention in Table 1a differs by 5.9 points in AWQ's favour on Llama-3-8B and by 0.6 and 3.7 points in GPTQ's favour on Qwen3-8B and Qwen3-14B. Source SNR does not separate the two methods, and on Llama-3-8B it orders them opposite to retention.
- **Task.** GSM8K has the lowest source SNR in all three models, below the next input by 0.49, 0.82 and 0.99 dB. Its N is higher than the other two inputs by 0.4 to 0.6 dB (Llama3-8B) and 1.3 to 1.8 dB (the two Qwen3 models); S differs by at most 0.32 dB. That supports the paper's sentence that the gap comes mainly from N (p.7). The whole task effect on source SNR is 0.6 to 1.3 dB.
- **Scale.** Source SNR spans 13.83 to 14.95 dB. The steps between neighbouring sizes are -0.32, +1.06, -0.33 and +0.39 dB, against drawn standard errors of roughly 0.2 to 0.4 dB over three inputs.
- **The summaries are not additive**; see Consistency check 6.

### Sensitivity of the source-SNR summaries (Supp. Table 5, p.25)

Spearman rank correlation between the main aggregation (channel median, layer median, module median) and four alternatives, over 67 configurations for M, 30 model-task pairs for S, and 201 configuration-task combinations for N and source SNR.

| Alternative | M | S | N | Source SNR |
|---|---|---|---|---|
| Ch25 | 0.999 | 0.956 | 0.986 | 0.998 |
| Ch75 | 0.998 | 0.961 | 0.988 | 0.995 |
| Ch99 | 0.976 | 0.689 | 0.910 | 0.962 |
| Layer mean | 0.998 | 0.957 | 0.985 | 0.995 |

The only notable deviation is S under Ch99 (0.689); source SNR stays at 0.962 or above (p.25).

### Cross-layer propagation (Fig. 4, p.8; text p.9; Supp. Figs. 4-5, pp.28-29; Supp. D.2, p.27)

Setting: Qwen3-0.6B to 14B, GPTQ-W3. Main text on WikiText-2; supplement repeats on HellaSwag and GSM8K.

- **Shares (panel a)**: propagated error dominates in the early, middle and late thirds of depth for every model; source error is noticeable early and secondary later; interaction is comparatively small in most stages (p.9, p.27). *Visual reading*: the interaction share looks larger for the 0.6B and 1.7B models than for the three larger ones. *Plot reading by eye (Fig. 4a)*: it reaches about 0.06 to 0.07 in the middle and late stages of the two small models and stays at or below about 0.02 for the three larger ones. The early-stage source share grows with model size, from about 0.07 (0.6B) and 0.11 (1.7B) to about 0.19, 0.24 and 0.29 (4B, 8B, 14B).
- **Gain (panel b)**: in the middle layers the smaller models show sustained amplification, the larger ones stay near or slightly below 1, with isolated peaks in a few layers of the larger models; values outside the plotted range (axis 0 to 2) are clipped (p.9; caption p.8). *Visual reading of Fig. 4b*: all five curves dip well below 1 in the first fifth of depth and all five end above 1 at the last block. The paper does not discuss either feature. *By eye*: the early dips reach about 0.02 to 0.1 at one block per model, and the last-block values are about 1.2 to 1.8.
- **Gain on the other two inputs** (*plot reading by eye*; Supp. Figs. 4b and 5b): the WikiText-2 picture does not carry over cleanly. On HellaSwag and on GSM8K the Qwen3-14B curve stays above 1 from about 0.5 to 0.93 of depth and peaks near 1.2 to 1.25. On GSM8K it is the highest of the five curves from about 0.72 to 0.93 of depth; the 0.6B and 1.7B curves fall to about 1 or below from about 0.8 of depth on, and Qwen3-4B sits near 1.05 to 1.1 from about 0.65 to 0.9. On WikiText-2 the same 14B curve stays at or just below 1. The supplement's summary sentence is limited to the middle layers (p.27) and does not mention this.
- **Recurrence fit (panel c; printed in the figures and p.27)**:

| Input | log-scale R² | Spearman |
|---|---|---|
| WikiText-2 (Fig. 4c) | 1.00 | 1.00 |
| HellaSwag (Supp. Fig. 4c) | 0.98 | 0.99 |
| GSM8K (Supp. Fig. 5c) | 0.92 | 0.98 |

  The paper notes local deviations, especially for Qwen3-8B on GSM8K, where the dropped term $D_l$ still matters (p.27). *Visual reading*: in Supp. Fig. 5c a cluster of Qwen3-8B points lies well below the diagonal (reconstruction above observation, by close to an order of magnitude at the lowest point). Since $R_l-\widehat R_l$ accumulates the dropped terms of all earlier blocks, this says the dropped terms are net negative in the first blocks of that model, which is what partial cancellation between new and propagated error would give; the gap then narrows as the error grows. In Supp. Fig. 4c (HellaSwag) a Qwen3-8B cluster lies above the diagonal instead (observation about 1.5 times the reconstruction), so the sign of the residual for the same model flips between inputs. Smaller offsets are visible on GSM8K for Qwen3-4B (below the diagonal over most of its range) and Qwen3-0.6B (above it at the low end).
- **Depth profiles (panels d, e; channel-median NSR)**: larger models show lower source NSR $Q_l$ and lower accumulated NSR $R_{l+1}$ across most layers, though adjacent scales are not strictly ordered (p.9, p.27). *Visual reading*: the curves form two clusters, 0.6B with 1.7B on top and 4B, 8B, 14B below, which mirrors the jump in W3 retention between 1.7B and 4B in Table 1b (44.2 to 72.4).
- **Accumulated NSR at the last block** (*plot reading, pixel analysis*): on GSM8K (Supp. Fig. 5d) the channel-median accumulated NSR ends at about 0.78, 1.04, 0.47, 0.69 and 0.65 for 0.6B, 1.7B, 4B, 8B and 14B; on HellaSwag (Supp. Fig. 4d) at about 0.76, 0.66, 0.30, 0.28 and 0.16. An NSR near 1 means the median channel carries as much error energy as signal energy. On the reasoning input the 8B and 14B models therefore finish with more accumulated error than the 4B model: the 14B curve rises through the whole depth and crosses above the 4B curve at roughly three quarters of depth, while the 4B curve peaks near 0.6 at mid-depth and then falls. Table 1b orders W3 reasoning retention the other way (65.7, 76.5 and 86.4 for 4B, 8B and 14B). The paper's sentence covers 'most layers' and adjacent scales (p.27); this inversion is between non-adjacent scales and sits in the last quarter of depth, the part that feeds the output head. On WikiText-2 (Fig. 4d, by eye) the end points are in scale order apart from near ties.
- Paper's summary: larger models both introduce less error per block and amplify it less (p.9).

### Supp. Fig. 1a (p.20): W3 de-randomized retention per benchmark, percent

| Model | Method | WinoGrande | HellaSwag | ARC-Easy | PIQA | SocialIQA | TriviaQA | MMLU | ARC-Challenge | StrategyQA | MathQA | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-2-7B | RTN | 76.9 | 84.8 | 86.8 | 87.0 | 74.7 | 56.2 | 32.4 | 72.2 | 56.1 | 81.4 | 5.1 |
| Llama-2-7B | AWQ | 83.6 | 89.0 | 93.5 | 91.9 | 89.3 | 76.4 | 58.5 | 77.9 | 55.4 | 69.4 | 40.9 |
| Llama-2-7B | GPTQ | 94.2 | 93.2 | 95.4 | 95.5 | 90.7 | 77.8 | 71.4 | 89.9 | 92.9 | 78.4 | 44.3 |
| Llama-2-7B | SPQR | 85.2 | 96.4 | 96.7 | 96.9 | 100.5 | 87.4 | 82.9 | 93.0 | 75.1 | 87.6 | 81.9 |
| Llama-2-13B | RTN | 83.6 | 92.8 | 94.4 | 89.4 | 82.7 | 80.7 | 73.4 | 79.9 | 55.4 | 74.7 | 36.2 |
| Llama-2-13B | AWQ | 84.2 | 92.6 | 95.4 | 94.8 | 91.9 | 90.8 | 82.7 | 86.0 | 58.8 | 86.2 | 56.7 |
| Llama-2-13B | GPTQ | 93.0 | 95.6 | 96.6 | 97.9 | 94.5 | 86.6 | 84.3 | 94.4 | 74.5 | 84.6 | 69.7 |
| Llama-2-13B | SPQR | 97.7 | 97.4 | 96.7 | 99.3 | 96.6 | 93.8 | 93.6 | 93.1 | 78.3 | 82.0 | 80.5 |
| Llama-3-8B | RTN | 47.3 | 57.4 | 71.9 | 69.0 | 55.5 | 34.6 | 32.5 | 42.8 | 8.4 | 44.9 | 0.4 |
| Llama-3-8B | AWQ | 71.7 | 86.3 | 93.9 | 89.9 | 82.6 | 69.6 | 72.9 | 78.2 | 69.0 | 60.2 | 49.4 |
| Llama-3-8B | GPTQ | 72.8 | 89.0 | 91.3 | 84.8 | 85.7 | 56.3 | 59.4 | 74.2 | 50.3 | 57.4 | 57.4 |
| Llama-3-8B | SPQR | 88.6 | 95.5 | 98.0 | 94.3 | 91.6 | 81.7 | 89.3 | 89.0 | 84.6 | 81.4 | 90.6 |
| Qwen2.5-7B | RTN | 17.0 | 45.1 | 70.3 | 54.9 | 55.2 | 16.9 | 63.2 | 45.4 | 48.8 | 32.2 | 0.0 |
| Qwen2.5-7B | AWQ | 74.3 | 90.6 | 94.9 | 91.1 | 91.8 | 80.9 | 85.1 | 85.2 | 79.2 | 74.1 | 81.8 |
| Qwen2.5-7B | GPTQ | 78.1 | 93.7 | 95.6 | 95.6 | 88.3 | 79.1 | 87.7 | 81.3 | 81.9 | 72.2 | 57.9 |
| Qwen2.5-7B | SPQR | 86.8 | 96.9 | 97.4 | 98.9 | 100.2 | 87.8 | 93.4 | 88.7 | 82.5 | 84.9 | 96.7 |
| Qwen3-8B | RTN | 39.8 | 53.4 | 74.9 | 71.0 | 51.5 | 27.3 | 37.3 | 42.7 | 17.2 | 27.5 | 5.9 |
| Qwen3-8B | AWQ | 91.2 | 87.8 | 93.7 | 93.5 | 83.4 | 71.2 | 86.6 | 84.1 | 73.1 | 72.3 | 87.8 |
| Qwen3-8B | GPTQ | 88.9 | 92.2 | 94.5 | 95.6 | 86.4 | 71.7 | 86.3 | 86.6 | 74.2 | 75.6 | 81.8 |
| Qwen3-8B | SPQR | 97.0 | 96.0 | 95.9 | 97.8 | 98.7 | 84.6 | 93.4 | 92.6 | 83.1 | 82.0 | 92.9 |
| Qwen3-14B | RTN | 63.6 | 81.2 | 87.6 | 79.8 | 79.6 | 38.5 | 79.3 | 76.8 | 40.0 | 58.1 | 44.1 |
| Qwen3-14B | AWQ | 93.6 | 91.6 | 96.0 | 94.2 | 93.2 | 79.2 | 90.3 | 87.6 | 67.2 | 82.1 | 94.2 |
| Qwen3-14B | GPTQ | 94.2 | 95.7 | 96.6 | 95.9 | 95.1 | 81.8 | 93.5 | 90.3 | 88.5 | 81.9 | 95.8 |
| Qwen3-14B | SPQR | 96.5 | 97.6 | 96.8 | 96.8 | 99.4 | 88.0 | 96.5 | 95.2 | 93.7 | 89.2 | 97.3 |
| Mistral-7B | GPTQ | 93.4 | 96.2 | 96.2 | 96.8 | 99.4 | 83.1 | 86.8 | 90.7 | 92.9 | 88.2 | 72.5 |

### Supp. Fig. 1b (p.20): W4 retention minus W3 retention per benchmark, percentage points

| Model | Method | WinoGrande | HellaSwag | ARC-Easy | PIQA | SocialIQA | TriviaQA | MMLU | ARC-Challenge | StrategyQA | MathQA | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-2-7B | RTN | 22.8 | 13.6 | 12.7 | 12.3 | 25.8 | 39.7 | 56.0 | 26.2 | 37.9 | 16.8 | 78.4 |
| Llama-2-7B | AWQ | 13.2 | 7.8 | 4.9 | 5.2 | 3.7 | 17.5 | 30.6 | 15.7 | 36.3 | 18.9 | 47.2 |
| Llama-2-7B | GPTQ | 2.6 | 5.8 | 2.7 | 4.2 | 4.5 | 18.4 | 22.1 | 7.9 | -13.0 | 14.4 | 47.2 |
| Llama-2-7B | SPQR | 14.8 | 2.5 | 2.8 | 2.5 | -1.4 | 10.2 | 13.3 | 7.9 | 2.3 | 7.6 | -5.1 |
| Llama-2-13B | RTN | 14.1 | 5.6 | 3.9 | 9.2 | 11.7 | 14.5 | 22.6 | 18.8 | 25.5 | 26.3 | 52.4 |
| Llama-2-13B | AWQ | 13.5 | 4.7 | 2.8 | 3.4 | 5.5 | 6.6 | 9.7 | 7.1 | -20.4 | 1.0 | 34.8 |
| Llama-2-13B | GPTQ | 5.6 | 3.6 | 2.1 | 1.9 | 2.2 | 10.7 | 11.4 | 5.0 | 16.1 | 10.0 | 22.8 |
| Llama-2-13B | SPQR | 2.9 | 1.9 | 2.2 | 1.2 | 2.9 | 4.7 | 3.0 | 2.9 | 19.5 | 16.4 | 8.5 |
| Llama-3-8B | RTN | 42.1 | 39.8 | 27.4 | 26.7 | 33.4 | 55.8 | 58.6 | 45.2 | 87.3 | 37.4 | 93.8 |
| Llama-3-8B | AWQ | 18.9 | 9.1 | 3.8 | 3.9 | 11.0 | 18.9 | 20.0 | 15.3 | -3.3 | 27.5 | 47.7 |
| Llama-3-8B | GPTQ | 25.5 | 8.2 | 8.6 | 12.0 | 11.7 | 33.4 | 31.9 | 17.7 | 41.7 | 31.8 | 38.6 |
| Llama-3-8B | SPQR | 10.8 | 3.0 | 1.3 | 4.1 | 5.0 | 14.0 | 9.3 | 8.6 | 13.2 | 14.6 | 12.5 |
| Qwen2.5-7B | RTN | 73.6 | 52.8 | 27.3 | 43.5 | 39.4 | 73.5 | 33.1 | 49.1 | 47.7 | 59.8 | 90.8 |
| Qwen2.5-7B | AWQ | 7.5 | 1.2 | 1.6 | 6.2 | 10.4 | 12.2 | 9.7 | 7.6 | 11.7 | 14.4 | 14.4 |
| Qwen2.5-7B | GPTQ | 13.8 | 4.7 | 2.8 | 5.2 | 10.8 | 15.5 | 10.5 | 13.3 | 11.1 | 20.1 | 43.4 |
| Qwen2.5-7B | SPQR | 10.3 | 2.0 | 0.5 | 3.2 | -4.5 | 7.5 | 5.2 | 8.8 | 14.8 | 10.4 | -3.3 |
| Qwen3-8B | RTN | 52.2 | 43.1 | 22.7 | 26.9 | 37.8 | 62.2 | 57.0 | 52.4 | 65.9 | 61.1 | 90.6 |
| Qwen3-8B | AWQ | 3.8 | 7.8 | 4.0 | 3.0 | 17.0 | 20.7 | 9.5 | 12.2 | 18.4 | 20.0 | 10.9 |
| Qwen3-8B | GPTQ | 6.5 | 5.8 | 5.2 | 3.2 | 12.5 | 23.6 | 11.7 | 11.0 | 24.3 | 19.9 | 16.7 |
| Qwen3-8B | SPQR | 0.4 | 3.3 | 3.6 | 1.7 | 0.0 | 10.6 | 5.3 | 5.8 | 6.8 | 13.8 | 7.4 |
| Qwen3-14B | RTN | 32.8 | 17.2 | 11.9 | 20.2 | 21.7 | 53.7 | 18.6 | 21.1 | 59.4 | 32.8 | 53.9 |
| Qwen3-14B | AWQ | 6.1 | 6.2 | 2.5 | -0.5 | 6.4 | 13.9 | 6.6 | 8.9 | 26.3 | 10.9 | 4.5 |
| Qwen3-14B | GPTQ | 5.8 | 3.4 | 2.1 | 3.9 | 4.3 | 15.3 | 6.0 | 7.7 | 10.3 | 8.8 | 3.5 |
| Qwen3-14B | SPQR | -2.6 | 1.6 | 2.7 | 2.0 | 1.5 | 10.0 | 2.9 | 3.7 | 5.4 | 7.7 | 2.9 |
| Mistral-7B | GPTQ | 9.4 | 2.8 | 3.5 | 2.9 | -2.0 | 14.1 | 10.0 | 7.5 | 3.3 | 12.2 | 15.1 |

The paper's reading (p.19): commonsense is better preserved at W3 than knowledge and reasoning; RTN drops across the widest set of benchmarks; AWQ, GPTQ and SPQR vary in relative order by model and task. Negative cells mean W3 retention above W4 retention (caption, p.20).

Notes on these cells (*mine*):

- Ten of 275 drop cells are negative: StrategyQA three times (-13.0, -20.4, -3.3), SocialIQA three times, GSM8K twice, PIQA and WinoGrande once each.
- W4 retention per benchmark is W3 plus drop. Llama-2-13B AWQ on StrategyQA is 58.8 - 20.4 = 38.4 at W4, against 55.4 + 25.5 = 80.9 for RTN. That one cell largely explains AWQ's low W4 overall on Llama-2-13B (90.1). A model that scores much worse at W4 than at W3 on a two-option task points to noise or an unstable run rather than a property of the method.
- GSM8K is the most fragile benchmark for RTN at W3 (5.1, 36.2, 0.4, 0.0, 5.9, 44.1). Under AWQ at W3 it splits by family: 40.9, 56.7, 49.4 for the three Llama models against 81.8, 87.8, 94.2 for the three Qwen models.
- Supp. Fig. 2 (p.21) shows the Qwen3 retention curves per task type (commonsense over WinoGrande, HellaSwag, ARC-Easy; knowledge over TriviaQA, MMLU; reasoning over StrategyQA, GSM8K, MathQA, ARC-Challenge). No values are printed beyond the W3 rows of Table 1b. The text says scale differences grow at W3, most for knowledge and reasoning, and all models fall sharply at W2 (p.21). *Plot reading by eye*: at W2 the 14B model still shows roughly 20% commonsense retention and the 0.6B model roughly 15% reasoning retention, not far below its W3 value of 20.9, while every other W2 point is under about 10%. These two points account for the non-monotone W2 row of Table 1b (6.3 and 8.4 at the two ends: with the other two task types at roughly 0 to 3, the equal-weight mean implies about 16 and 21 for the outlying type, which matches the plot). A de-randomized score that barely moves between W3 and W2 for the smallest model looks like a floor in the reasoning group, for example a near-constant answer scoring above the nominal random baseline on a two-option task, and not like retained reasoning. That is my reading; the paper does not discuss it.

### Consistency checks (my arithmetic on the printed numbers)

1. Table 1a is internally consistent: W3 overall equals the mean of the three task-type columns and W4→W3 equals W4 minus W3 in all 25 rows, to rounding.
2. Task-type means recomputed from the Supp. Fig. 1a cells match Table 1a in 24 of 25 rows (all differences within 0.06). **Exception: Llama-2-7B SPQR reasoning.** The four cells (93.0, 75.1, 87.6, 81.9) average 84.4; Table 1a prints 87.2.
3. Overall drops recomputed from Supp. Fig. 1b match Table 1a within 0.1 in 23 of 25 rows. **Exceptions**: Llama-2-7B SPQR (6.4 from the cells vs 5.7 printed) and **Qwen2.5-7B AWQ (9.45 from the cells vs 2.8 printed)**. For the latter the cells imply a W4 overall of about 93.3, not the 86.7 in Table 1a. Fig. 1b's AWQ median (10.8) agrees with Table 1a (with 9.45 in place of 2.8 the median of the six AWQ drops would be 10.98), and the Qwen-2.5 marker in Fig. 1b's AWQ column sits near 2.8 (by eye). So either Table 1a and Fig. 1b or Supp. Fig. 1b is wrong for this row. The smallest AWQ drop in the paper, and its lowest W4 value, rest on this disputed row.
4. **Table 1b disagrees with Table 1a for the same configurations.** Qwen3-8B GPTQ: W4 95.9 vs 97.4; W3 81.2 vs 83.3; knowledge 77.4 vs 79.0; reasoning 76.5 vs 79.5. Qwen3-14B GPTQ: W4 98.1 vs 98.1; W3 87.9 vs 90.8; knowledge 83.6 vs 87.6; reasoning 86.4 vs 89.1. The scale analysis uses nine benchmarks instead of eleven (p.18), but it drops only PIQA and SocialIQA, so knowledge and reasoning use identical benchmarks in both tables and should agree. Recomputing the nine-benchmark values from Supp. Fig. 1a gives 83.5 overall (commonsense 91.9) for Qwen3-8B and 90.8 (commonsense 95.5) for Qwen3-14B, not the 81.2 (89.5) and 87.9 (93.7) of Table 1b. The nine-benchmark W4 values recomputed from Supp. Fig. 1a plus 1b are 97.3 and 98.1, against 95.9 and 98.1 in Table 1b. The paper gives no explanation. Possibly the scale study used separate quantized checkpoints or a separate evaluation run; that is speculation.
5. Exposition: p.9 describes the term dropped from the reduced recurrence as the interaction term $R^I_l$. Sec. 4.4 (p.14) shows the dropped term is $D_l$, which is $R^I_l$ plus three signed cross terms (Eq. 17). The cross term $2\langle P_l,C_l\rangle$ is not an interaction energy and can be the larger part.
6. **The plotted M, S and N do not add up to the plotted source SNR** (plot readings; added by the verification pass). Eq. (1) is exact per channel, but Fig. 3 plots each quantity after its own median over channels, layers and modules and a mean over inputs. $M+S-N$ of the plotted values exceeds the plotted source SNR by 0.1 to 0.5 dB for RTN and AWQ and by 0.8 to 1.8 dB for GPTQ and SPQR in Fig. 3b, and by 0.7 to 1.4 dB in Fig. 3d, where the whole spread of source SNR across the five sizes is 1.1 dB. This is what separate medians do and is not an error in the paper. It does mean the component panels cannot be summed to explain the SNR panel. Summing them would rank the Qwen3 sizes 4B, 8B, 14B, 1.7B, 0.6B from high to low, while the plotted SNR ranks them 14B, 4B, 8B, 0.6B, 1.7B; and it would put GPTQ 0.7 to 1.0 dB above AWQ where the plotted SNR has them tied. The paper's reading of the scale panel, in which the rise in M together with the falls in S and N is said to give larger models a higher source SNR (p.7), rests on adding the panels, and the plotted values do not support that step.

## Ablations and sensitivity

What the paper varies:

- **SNR summary statistic** (Fig. 2b, p.5): five summaries. All agree for bit-width; they diverge for scale (Ch99 67.7%, Global Energy 47.7%).
- **Aggregation of M, S, N** (Supp. Table 5, p.25): channel percentile 25 / 75 / 99 instead of 50, and layer mean instead of layer median. Rank correlations above 0.95 except Ch99 (S 0.689, N 0.910).
- **Per-module breakdown** (Supp. Fig. 3, p.24): the four factor effects are qualitatively the same in each of the seven projections (p.23).
- **Input set for the propagation analysis** (Supp. Figs. 4-5): the paper says HellaSwag and GSM8K show the same main observations as WikiText-2, with a weaker fit on GSM8K (0.92) (p.27). The plot readings in the Results section show two departures that the text does not mention: Qwen3-14B's gain stays above 1 through most of the second half of depth on both inputs, and on GSM8K the 8B and 14B models end with more accumulated NSR than the 4B model.
- **Benchmark set** for the scale study: nine instead of eleven benchmarks (p.18); not presented as an ablation.

What it does not vary: calibration data, calibration size, calibration seed, quantization seed, group size or granularity, clipping or scale rule, number of SNR input examples (always 128), sequence length (always at most 1024), handling of the first token, and the method or bit-width used in the propagation analysis (GPTQ-W3 only). No repeated runs are reported for any retention number.

## Limitations

Stated by the authors:

- The study is limited to weight-only PTQ; the quantitative findings should not be extrapolated to activation quantization, QAT or combined compression (pp.10-11).
- The causal role of source and accumulated errors in downstream degradation is left to future work (p.11).
- For model scale, agreement between SNR and retention depends on how SNR is summarized: it holds for the typical-channel medians and not for Median Ch99 (67.7%) or Global Energy (47.7%) (p.5).
- The scale trend in source SNR is not strictly monotone (p.7), and source and accumulated NSR are not strictly ordered between adjacent scales (p.9, p.27).
- The dropped residual term can matter locally, notably Qwen3-8B on GSM8K (p.27).
- The ordering of S in the extreme upper channel tail differs from the median-based ordering (p.25).
- There is no limitations section.

Mine:

1. **Quantizer and calibration settings are missing.** Granularity, group size, grid symmetry, scale or clipping rule, calibration dataset, sample count and sequence length are not given for any method. The method comparison cannot be reproduced from the PDF, and method effects are confounded with these choices. Two signs that the grids differ between methods: RTN's M sits 0.4 to 0.5 dB below GPTQ's in all three models of Fig. 3b (plot reading) and below it in all seven modules of Supp. Fig. 3b (by eye), which derivation (f) rules out on a shared grid; and RTN here is far weaker than RTN elsewhere (see Relation to other work). Part of what the paper calls a method effect is therefore a grid effect.
2. **Bit budgets are not matched or reported.** SPQR is compared at nominal W3 and W4. SpQR stores outliers in 16 bits and per-group statistics, so its average bits exceed the base width (`SpQR.md`, size model Eq. 4: about 3.63 bits for 3-bit codes in one worked example). The paper gives no average-bits figure, so SPQR's lead may partly be extra bits.
3. **No seeds, no variance, no raw accuracies.** One run per configuration as far as the text shows. De-randomized retention amplifies noise on tasks with a small FP margin; ten cells show W3 above W4, including swings of 13 and 20 points on StrategyQA. Without FP accuracies and test-set sizes the reader cannot tell which differences are real.
4. **Internal inconsistencies** in the headline tables (Consistency checks 2-4): one SPQR row, one AWQ row, and the two overlapping columns of Table 1b.
5. **Uncommented anomaly**: AWQ below RTN at W4 on five of six models.
6. **Figure construction.** Fig. 1a pools four methods at W4 and W3 but only GPTQ at W8 and W2 (Supp. Table 2), so the W3-to-W2 segment also changes the method mix. Fig. 1b's GPTQ box has seven models, the others six. The drop metric favours methods that are weak at W4.
7. **Validation of SNR is ordinal and has no baseline proxy.** The one-factor-at-a-time design is controlled, and the paper presents the ordinal test as a deliberate choice that avoids predicting absolute retention (p.5). The gaps are these. Agreement for bit-width is nearly guaranteed for any quantity that is monotone in bits. There is no comparison with simpler proxies (weight-space error M alone, calibration reconstruction loss, perplexity), so the claim that SNR is informative beyond them is untested. The typical-channel summary was chosen after seeing that Global Energy fails for scale (47.7%), on the same data. Pairs are not independent, so the binomial p-values are optimistic. No SNR values are tabulated. Retention for the WikiText-2 input is undefined.
8. **The explanatory quantities are never tested against retention.** Fig. 2 validates the accumulated channel-wise SNR. Source SNR, M, S, N, $G_l$, $Q_l$ and the final-layer NSR are not correlated with retention anywhere, and the task factor is excluded from the agreement test. The statement that reasoning degrades more because its activations align more with the error rests on one three-input comparison (Fig. 3c) whose SNR axis spans 6 dB; the GSM8K gap itself is 0.5 to 1.0 dB (plot reading). The plot readings give three cases where an explanatory quantity and retention do not line up: AWQ and GPTQ are tied on source SNR while their W3 retention differs by 5.9 points one way on Llama-3-8B and 3.7 points the other way on Qwen3-14B (Fig. 3b against Table 1a); source SNR falls from 0.6B to 1.7B and from 4B to 8B while retention rises (Fig. 3d against Table 1b; the paper concedes the non-monotone trend, p.7 and p.9); and on GSM8K the last-block accumulated NSR is lowest for the 4B model, not for 8B or 14B (Supp. Fig. 5d).
9. **Task comparison is confounded by input format.** The three inputs differ in length and structure (contiguous 1024-token text, short context-ending pairs including three wrong endings each, long five-shot prompts). Energies are summed over all non-padding tokens (p.18) with no statement about the first token. [FROM MEMORY] The first token of a sequence often carries very large activation norms; `SpinQuant.md` records such first-token outliers. Its share of the summed energy depends on sequence length, so differences in S and N across inputs may partly reflect format, not task type.
10. **Scale comparison of S and N is confounded by width** (derivation (c)). [FROM MEMORY] Qwen3 hidden sizes run from 1024 (0.6B) to 5120 (14B); if so the activation-blind baseline moves by about 7 dB across the family, the same order as the whole S and N axis range in Fig. 3d. The paper's statement that S and N fall with scale (p.7) is at least partly this. A rough test with the plot readings of Fig. 3d (*mine*): [FROM MEMORY] taking hidden sizes $d$ of 1024, 2048, 2560, 4096 and 5120 for the five models, $S+10\log_{10}d$ is -2.6, -1.5, -1.1, -0.5 and -0.3 dB and $N+10\log_{10}d$ is -6.4, -5.1, -5.8, -5.0 and -4.7 dB. Neither falls with scale; the width-normalized S rises by about 2.3 dB. On this reading the fall of S and N in Fig. 3d is entirely a width effect. The width-free difference $S-N$ is 3.7, 3.6, 4.7, 4.6 and 4.4 dB. Caveats: the hidden sizes are from memory, and the module median is assumed to fall on a projection whose input width is the hidden size (six of the seven are, if the sizes are right).
11. **The scale effect on source SNR is small and noisy**: 1.1 dB between the lowest and the highest size (plot reading), not monotone, with standard errors over three inputs (about 0.2 to 0.4 dB) that overlap for three of the four neighbouring pairs. By eye in Supp. Fig. 3d it comes from the attention projections only.
12. **Propagation analysis is narrow.** One family, one method, one bit-width. Scale is confounded with depth, width and training differences between Qwen3 sizes; the paper names depth and width as its reason for looking at propagation (p.9) but does not separate them. The scale pattern in the gain is also input-dependent: on HellaSwag and GSM8K the 14B model shows sustained gain above 1 in the second half of depth (plot reading, Supp. Figs. 4b and 5b). $G_l$ is measured from the same passes, depends on the direction of the actual accumulated error, and is therefore not a property of the FP model; nothing shows that it transfers to another method or bit-width. The fit in Fig. 4c is an identity check on the size of $D_l$, not an out-of-sample prediction. Relative gain mixes error growth with signal growth. The share plot omits the cross terms, so shares are not a partition of the total error. Panels d and e use a different statistic from the one the recurrence is written for.
13. **Design implications are untested.** Task-aware calibration and amplification-aware mixed precision (p.10) have no experiment. Methods that already target propagated or loss-relevant error are neither evaluated nor cited (GPTAQ, GuidedQuant, block-wise reconstruction; see below).
14. **Coverage.** No perplexity, no generation quality beyond exact match, no long-context or dialogue tasks, no model above 14B, no activation or KV-cache quantization, no cost or runtime.
15. **Claims stronger than the evidence.** That SNR reliably captures downstream degradation (p.2) rests on pairwise ordinal agreement that fails for one of the two summary families on the scale factor. That larger models benefit from weaker amplification (abstract) is shown for five Qwen3 models under one setting, and in the paper's own supplementary plots it holds on WikiText-2 but not cleanly on HellaSwag or GSM8K: there the largest model amplifies through the second half of depth, and on GSM8K the 8B and 14B models end with more accumulated NSR than the 4B model (plot readings). That errors become harmful mainly through alignment and accumulation (p.10) is correlational.
16. **The decomposition is exact per channel, but the reported summaries are not additive** (Consistency check 6). The account built on Fig. 3 treats the M, S and N panels as if they summed to the SNR panel. For GPTQ and SPQR the plotted values miss that sum by 0.7 to 1.8 dB, which is as large as the task effect (0.6 to 1.3 dB) and the scale effect (1.1 dB) being explained and larger than the AWQ-GPTQ difference. The large method gaps (RTN against SPQR, about 5.4 to 6.5 dB) are not affected.

## Relation to other work in this project

- **`GPTQ.md`**. GPTQ's objective is per-layer with quantized-prefix inputs, and that note records no analysis of error accumulation with depth. This paper supplies a depth-resolved measurement for GPTQ-W3 (propagated share dominant; gain profile). Derivation (d) puts GPTQ's objective in this paper's terms: it raises $M-N$, and the paper finds GPTQ's M low (p.7).
- **`AWQ.md`**. In AWQ's own tables, as recorded in that note, AWQ is ahead of GPTQ at INT3-g128 on Llama-2 perplexity and is never behind RTN. Here GPTQ leads AWQ at W3 on four of six models and AWQ trails RTN at W4 on five of six (Table 1a). Metrics differ (retention vs perplexity) and this paper's group size and calibration are unknown, so this is a tension, not a refutation. `EvaluatingQuantizedLLMs.md` also records AWQ below RTN in places (W4 on LongEval for Vicuna, W2 on LAMBADA for LLaMA2-70B). The finding that AWQ has a competitive M but a larger N (p.7) is new: a single per-layer scaling exponent plus clipping reduces weight error but does not steer it away from activation energy the way Hessian-based compensation does.
- **`SpQR.md`**. SpQR's paper has baselines only at 4 bits and perplexity or five zero-shot tasks. This paper adds SPQR against RTN, AWQ and GPTQ at nominal W3 on 11 tasks, where it leads on all six models, and attributes the lead to both higher M and lower N. Bit accounting is absent, which that note shows is essential for SpQR.
- **`GPTQv2.md` (GPTAQ)**. GPTAQ argues that layers should be calibrated against FP outputs because upstream error accumulates even in weight-only quantization. This paper's shares (propagated error dominant in every depth stage) are direct support for that premise, and $\langle P_l,C_l\rangle$ in $D_l$ is exactly the quantity an asymmetric correction tries to make negative. The paper does not evaluate GPTAQ.
- **`TaskStratifiedScaling.md`**. Same group, same Qwen3 family, GPTQ only; cited as [8], with the venue printed here as Findings of ACL 2026 (p.15), which that note lists as not printed. That paper fits accuracy laws and found reasoning most bit-sensitive on Qwen3; here knowledge and reasoning alternate as the weakest type across sizes (Table 1b). The 2-bit collapse agrees. That paper found that both the group-size exponent (0.073 to 0.117) and the calibration-size exponent (0.032 to 0.103 in magnitude) grow when the fit is restricted to 3 bits, as recorded in that note; this one reports neither setting.
- **`EvaluatingQuantizedLLMs.md`** (cited as [9]). Mostly an RTN study with group-wise asymmetric weights; AWQ and SmoothQuant appear as secondary methods. It reports LLaMA2-7B GSM8K at 15.62 under W3 RTN against 26.76 FP16 (about 58% by simple ratio, my arithmetic). Here Llama-2-7B RTN W3 retains 5.1% on GSM8K. I read the gap as pointing to a coarser RTN grid here rather than to prompt differences; the paper gives no setting that would confirm it. Both agree that W4 is mostly safe, W3 hurts small models and reasoning, and W2 collapses.
- **`FragCal.md`**. Tests the calibration implication directly. Task-informed calibration gave +0.23 pp for GPTQ and -0.04 pp for AWQ at W3 (confidence intervals include zero), with clear gains only at W2 for iterative methods, and it found local objective and accuracy decoupled. So the suggestion on p.10 is not supported at W3 for the single-pass methods studied here. A sharper test would measure N on task activations before and after task-informed calibration.
- **`GuidedQuant.md`**. Already weights layer output error by end-loss gradients, which is one concrete form of suppressing only the errors that matter. S and N here use activation second moments only, with no loss information. A loss-weighted N is the natural bridge.
- **`ScaleSensitivity.md`**. Shows that the scale rule alone moves 3-bit per-channel GPTQ on Llama-3.1-8B from 11.756 (Proxy-static) to 41.473 (Min-max) WikiText-2 perplexity without rotation, with the analytic rule failing outright there. In this paper's terms the scale rule mainly sets M. Since the rule used here is unstated, the method ranking at W3 and the weak Llama-3-8B GPTQ row (67.5) cannot be separated from it. Both papers identify 3 bits as the regime where choices separate.
- **`PerturbationStudy.md`**. Found that perturbation shape matters at matched norm, without any layer-wise view. N is a concrete second axis beside norm (M): equal M, different effect.
- **`2507.18553-gptq-babai.md`**. Its error bound is on $\lVert X\delta w\rVert^2$, the numerator of N times $\lVert\delta w\rVert^2$. Its ordering result (act-order and min-pivot help Q, K, V and gate/up, barely O and down) could be checked against the module-wise N of Supp. Fig. 3.
- **`SpinQuant.md`, `ResQ.md`**. Both report activation SQNR per layer or end-to-end for weight-and-activation quantization. This paper is the weight-only counterpart, resolved by channel percentile, and its Global Energy failure on the scale factor is a caution for end-to-end SQNR numbers.
- **`BAQ.md`, `AMQ.md`, `SliMLLM.md`** (mixed precision). BAQ allocates bits from a local Hessian-weighted layer loss and SliM-LLM from a local Hessian-based salience per group; AMQ searches per-layer bit-widths using an end-to-end sensitivity (quality loss when one layer alone is dropped to 2 bits). The paper argues allocation should follow amplification and alignment rather than local error (p.10), which sides with the end-to-end view, but it gives no allocation rule. $\prod_{j>l}G_j$ from Eq. (19) is a candidate weight to compare against them.
- **Cited prior work that is not in this project.** The paper names two works as the closest users of SNR-style internal measures: Zhou, Kurz and Zhao on pruning versus quantization for small language models [15] and Federici et al. on a concentration-alignment view of quantization error [16] (p.2; references p.16). It also cites the same group's two-failure-modes paper [14] (p.2, p.16). No comparison with [16] is given, so how much of the M/S/N split is new relative to that alignment analysis cannot be judged from this PDF. Worth adding [16] to the inbox.
- **Project notes not compared above** (added by the verification pass; titles and headers checked, contents not compared). Two more cited works have notes here: [5] is `StrategyEvaluation.md`, and [11] is `InstructionEvaluation405B.md` (same five authors and arXiv number 2409.11055 under a later title, per that note's header). `QEP.md` (Quantization Error Propagation), `CrossLayerCompensation.md` and `WhyPTQWorks.md` are in the project and the first pass does not mention them (their files are dated after it). Their titles and procedure listings concern cross-layer error propagation, and `WhyPTQWorks.md` lists a per-block recurrence with a source split. This paper cites none of the three. They are the first places to look for overlap with Sec. 2.4 and for the comparison that Limitations 13 says is missing.

## Open questions and research hooks

1. **Bit-matched method comparison.** Rerun Table 1a with measured average bits per weight for every method and SPQR at an equal budget. Does SPQR's W3 lead survive?
2. **Does SNR beat simpler proxies?** Repeat the Eq. (6) agreement test with M alone, calibration-set reconstruction loss, perplexity and KL of output logits. Report which proxy orders method and scale pairs best.
3. **Test the explanatory quantities.** Correlate final-block accumulated NSR $R_L$, $\widehat R_L$ and source SNR with retention across the 67 configurations; include the task factor.
4. **Width-normalized alignment.** Report $N+10\log_{10}d_{\mathrm{in}}$ and $S+10\log_{10}d_{\mathrm{in}}$. Prediction from derivation (b): RTN sits near 0 dB excess, GPTQ and SPQR below it. Check whether the scale trend in N survives. A first pass on the plot readings, with [FROM MEMORY] hidden sizes of 4096, 4096 and 5120 for the three models of Fig. 3b, gives an excess $N+10\log_{10}d$ of about -0.4 to -1.0 dB for RTN, -1.0 to -2.2 for AWQ, -3.3 to -5.0 for GPTQ and -4.3 to -6.7 for SPQR. That fits the prediction. For scale, Limitations 10 finds that the width-normalized S and N do not fall.
5. **First-token control.** Recompute S, N, $R_l$ and $G_l$ with the first token excluded and with per-token normalization. Prediction: the early-depth dips in $G_l$ coincide with the block where the first-token norm jumps.
6. **Split G into error gain and signal growth** ($G_l=a_l/g_l$). Is the small-model amplification in the middle layers a larger $a_l$ or a smaller $g_l$?
7. **Transfer of G.** Measure $G_l$ under GPTQ-W3 and use it with $Q_l$ from another method or bit-width to predict that configuration's $R_L$. If it transfers, $\prod_{j>l}G_j$ is a cheap layer-sensitivity score.
8. **Amplification-aware mixed precision.** Choose per-block bits to minimise $\sum_l\big(\prod_{j>l}G_j\big)Q_l(b_l)$ under a budget and compare with BAQ, AMQ and uniform allocation at 3 bits average.
9. **Compensation meter.** Track the sign of $\langle P_l,C_l\rangle$ per block for GPTQ, GPTAQ and block-wise methods. A propagation-aware method should push it negative; the reduced recurrence would then over-predict, as it already does for Qwen3-8B on GSM8K.
10. **Causal tests.** (a) Swap one quantized block back to FP and measure the change in retention against the predicted change in $\widehat R_L$. (b) Inject synthetic weight noise with fixed M and controlled N (rotate $\delta w$ toward or away from the top eigenvectors of $\bar\Sigma$) and measure retention.
11. **Where does W2 fail?** Run the propagation analysis at W2 and W4. Is the collapse in $Q_l$ (source) or in $G_l$ (amplification)? Same question for RTN at W3.
12. **Task-aware calibration through N.** For GPTQ calibrated on generic vs task text, measure N on task activations. Links directly to the FragCal result.
13. **Scale rule in M/N terms.** For the scale rules of `ScaleSensitivity.md`, does the rule change only M or also N?
14. **Resolve the anomalies.** Why is AWQ below RTN at W4 here, and which of Table 1a and Supp. Fig. 1b is right for Qwen2.5-7B AWQ? Needs raw accuracies and seeds.
15. **Other compression.** Extend Eq. (11) to activation and KV-cache quantization, where the block function and its input are both perturbed at once and the interaction term should grow.
16. **Input-dependent amplification** (added by the verification pass). Why does Qwen3-14B hold $G_l$ near 1 on WikiText-2 but above 1 through the second half of depth on HellaSwag and GSM8K (Supp. Figs. 4b, 5b)? Test whether it tracks sequence length or the few-shot prefix, and whether the last-block accumulated NSR, not the across-layer median used in Fig. 2, orders 4B, 8B and 14B the way GSM8K retention does.

## Reproducibility

- **Code**: COSQuant toolkit is public (p.2, p.15). The analysis code for source SNR and propagation is not yet released (p.15).
- **Data**: benchmark datasets are public from their original sources (p.15).
- **Given**: model list and coverage (Supp. Tables 1-2, p.18); benchmark list with formats and random baselines (Supp. Table 3, p.19); retention formula and aggregation (p.11); SNR input construction with 128 examples per task, maximum length 1024, seed 42 (p.18; Supp. Table 4); near-tie threshold of 1.0 percentage point and the binomial test (p.12); aggregation rules for every figure (pp.12-14, 23, 26); all equations.
- **Seeds**: only the seed for selecting SNR inputs (42, p.18). No quantization or calibration seeds; no repeated runs.
- **Missing**: every quantizer hyperparameter (group size, symmetry, clipping, GPTQ damping and ordering, AWQ grid, SPQR outlier threshold and statistic bits); calibration dataset, size and sequence length; exact checkpoints and revisions (base or instruct variants are not specified; Llama-3-8B is cited to the Llama 3 Herd of Models report, p.16); evaluation harness, prompts and few-shot settings; FP accuracies; average bits per weight; hardware; runtime; memory.
- **Runtime**: not reported anywhere.
- **Can the headline numbers be reproduced from the PDF alone?** No. Table 1 depends on unreported quantizer and calibration settings, and two rows of Table 1a plus two columns of Table 1b do not agree with the paper's own supplementary figure. The decomposition formulas (Eqs. 7-9, 10-19) are fully specified and can be reimplemented.

## Verification log

Independent check on 2026-12-25 against the 29-page PDF: the page-marked text, all ten three-page PDF chunks (every page viewed as rendered), and 6000 x 8486 px renders of pp.3-6, 8, 20, 21, 24, 28 and 29 for the tables and figures.

**Claims checked: about 1,070** (843 + 22 + 203).

- 843 transcribed cells, compared one by one with the extracted text (by script, except the Fig. 1b medians and the fit statistics, which were read): Table 1a (150), Table 1b (35), Supp. Fig. 1a (275), Supp. Fig. 1b (275), Supp. Table 3 (55), Supp. Table 4 (12), Supp. Table 5 (16), Fig. 2b (15 rates with their n and stars), Fig. 1b medians (4), recurrence-fit statistics (6). No mismatch. The extracted text was then checked against the rendered pages: Table 1 and both Supp. Fig. 1 heatmaps were viewed in full at high resolution and spot-checked row by row, including all ten negative cells and both disputed rows.
- 22 displayed equations, covering Eqs. (1)-(19) and (S1)-(S19), compared symbol by symbol with the rendered pages. No mismatch.
- 203 other statements, tallied by section: header 8, read coverage 5, core problem 9, mathematics prose and derivations 49, algorithm 7, experimental setup 17, results 54, ablations 6, limitations 21, relation to other work 20, reproducibility 7.
- Every derived number was recomputed by script from the printed tables: the per-method means and ranges, the row counts (25 of 25, 10 of 25), the method win counts, the Fig. 1b medians, the Fig. 2b implied counts and exact binomial p-values, the candidate-pair counts (180 / 216 / 87 and 234 / 216 / 168), Consistency checks 1-4, the negative-cell counts and the 812 evaluations. All reproduce.
- Result: no error in any transcribed number, derived number or equation. One reference error (row 1 below). The first-pass visual readings (bar order in Fig. 3b, gain dips and end values in Fig. 4b, interaction share, two clusters in Fig. 4d and 4e, down projection lowest, Qwen3-8B cluster in Supp. Fig. 5c) all hold on the high-resolution render.

**Corrections**

| # | Location | What the note said | What the paper (or cited source) says | Page |
|---|---|---|---|---|
| 1 | Mathematics 5, notation line | H and F notation attributed to Supp. Table 6 | H and F are defined in Sec. 4.4 and Supp. D.1; Supp. Table 6 lists only the NSR symbols | pp.13, 25, 27 |
| 2 | Results, recurrence fit, visual reading | The Qwen3-8B cluster below the diagonal in Supp. Fig. 5c means $D_l<0$ there | $R_l-\widehat R_l$ accumulates the dropped terms of all earlier blocks (Eqs. 16-18), so the plot shows a net negative sum over the first blocks; on HellaSwag the same model lies above the diagonal | pp.14, 28-29 |
| 3 | Ablations, input-set bullet | HellaSwag and GSM8K give the same qualitative picture as WikiText-2, stated as fact | That is the paper's own summary. The plotted curves depart from it for Qwen3-14B (gain above 1 over about 0.5 to 0.93 of depth) and at the end of the network on GSM8K | pp.27-29 |
| 4 | Limitations (mine) 7, heading | Validation is ordinal and uncontrolled | The comparison varies one factor at a time with the others fixed, and the paper presents the ordinal design as deliberate. Reworded to the real gap, the missing baseline proxy | pp.5, 12 |
| 5 | Limitations (mine) 12 | Scale confounded with depth and width, as if unacknowledged | The paper names depth and width as its reason for the propagation analysis; it does not separate them | p.9 |
| 6 | Relation, `EvaluatingQuantizedLLMs.md` | RTN-only study | That project note records AWQ and SmoothQuant results too, as this note's own AWQ bullet says | project note, not the PDF |
| 7 | Relation, `TaskStratifiedScaling.md` | Group-size exponent grows at 3 bits, the calibration-size exponent to a lesser degree | That project note records 0.073 to 0.117 for group size and 0.032 to 0.103 for calibration size, so the calibration exponent grows more | project note, not the PDF |
| 8 | Ledger, pages_read | Availability statements on pp.15-17 | The availability statements are on p.15 only; the reference list runs pp.15-17 | p.15 |

Two statements were tightened without being wrong. The error-bar groups in Fig. 3 moved from inference to confirmed (three inputs, n = 3). The read-coverage sentence that no number is read off a plot now applies to the first pass only.

**Added**

1. Plot readings of Fig. 3b, 3c and 3d (three tables) and what they show: AWQ has the highest M; SPQR's lead over AWQ is all N; AWQ and GPTQ are tied on source SNR while retention differs; the GSM8K gap is 0.5 to 1.0 dB; the scale effect is 1.1 dB.
2. Consistency check 6 and Limitations 16: the plotted M, S and N do not add up to the plotted source SNR, by 0.7 to 1.8 dB for GPTQ and SPQR.
3. Gain on HellaSwag and GSM8K: Qwen3-14B stays above 1 through most of the second half of depth (Supp. Figs. 4b, 5b). This cuts against the abstract's claim that larger models amplify less.
4. Last-block accumulated NSR on GSM8K and HellaSwag (Supp. Figs. 4d, 5d): on GSM8K the 8B and 14B models end above the 4B model.
5. Width-normalized S and N for the five Qwen3 sizes (Limitations 10) and the N excess per method (Open question 4). Both depend on [FROM MEMORY] hidden sizes.
6. Supp. Fig. 3: caption details, and the by-eye reading that the scale effect on source SNR sits in the attention projections.
7. Fig. 4a shares by eye: the early-stage source share grows with model size.
8. Supp. Fig. 2 at W2: the two points behind the non-monotone W2 row of Table 1b, and a possible floor in de-randomized reasoning retention for Qwen3-0.6B.
9. Fig. 2b: n = 65 is not a multiple of 3, which constrains how retention was paired with the three inputs.
10. Fig. 1: the W4 and W3 medians of Fig. 1a equal the 25-row medians; the Mistral marker in the GPTQ box and the Qwen-2.5 AWQ marker near 2.8 in Fig. 1b.
11. One more author-stated caveat under stated limitations: the scale agreement depends on the SNR summary (p.5).
12. Consistency checks 3 and 4: the alternative AWQ median (10.98) and the nine-benchmark W4 values.
13. Relation to other work: project notes for cited works [5] and [11], three notes on error propagation that the first pass does not mention, and Open question 16.

**Criticisms re-examined and kept**: AWQ below RTN at W4 on five of six models; the three internal inconsistencies between Table 1a, Table 1b and Supp. Fig. 1; the $R^I_l$ versus $D_l$ wording on p.9; the different-grid inference for RTN and GPTQ (now backed by the plot reading); non-independent pairs in the binomial test; the width confound (now backed by a rough test); the missing quantizer, calibration and bit-budget settings. The paper addresses none of them.

**Could not verify**

- Which side is right in the three internal inconsistencies (Qwen2.5-7B AWQ at W4; Llama-2-7B SPQR reasoning; Table 1b against Table 1a). That needs raw accuracies, which the paper does not print.
- The candidate-pair reconstruction for Fig. 2b. The arithmetic reproduces, but the paper does not state the configuration pool or the inputs used.
- The [FROM MEMORY] hidden sizes for Qwen3 and Llama-3-8B. They are not in the PDF, and nothing in the PDF contradicts them. The width-normalized numbers stand or fall with them.
- The plot readings against printed values, because there are none. The pixel readings are self-consistent: the Fig. 3b bars equal the means of the Fig. 3c bars to 0.05 dB, and Fig. 3d agrees with Fig. 3b to 0.07 dB. The by-eye readings (gains, shares, Supp. Fig. 2, Supp. Fig. 3d, Fig. 1a) are rougher: roughly 0.05 in gain, 0.02 in share, 0.3 dB and 2 retention points.
- Cross-references to other project notes. The specific numbers quoted from `SpQR.md`, `EvaluatingQuantizedLLMs.md`, `FragCal.md`, `ScaleSensitivity.md`, `AWQ.md`, `GPTQ.md`, `TaskStratifiedScaling.md`, `2507.18553-gptq-babai.md`, `AMQ.md`, `SpinQuant.md` and `ResQ.md` were found in those notes by search. The bullets on `GuidedQuant.md`, `PerturbationStudy.md`, `BAQ.md`, `SliMLLM.md` and `GPTQv2.md` were checked only for the general description. None of this was checked against the other papers' PDFs.
- The state of the COSQuant repository. The note's statements come from p.2 and p.15; no web access was used.

**Ledger** (`ptq/research_notes/ledger/SignalNoisePTQ.csv`): present, well-formed, eight columns as in `AWQ.csv`, and in agreement with the read coverage. Two wording changes: p.15 for the availability statements, and the not_read field now records the verification-pass plot readings.

**Verdict**: sound after fixes. No numeric or equation error; eight small corrections; thirteen additions, of which items 2 to 5 bear on the paper's headline claims.
