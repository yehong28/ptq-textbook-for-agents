# Adapting to Any Bit-Width: Channel-Wise Mixed-Precision Quantization for LLMs (CMPQ)

**Title check: the wording differs from the assignment, but it is the same paper.** Page 1 prints the title above (with "Any" in italics). The assignment and the local index (`ptq/inbox/text/2410.13056/index.md`) use "Channel-Wise Mixed-Precision Quantization for Large Language Models". The page-1 margin stamp is arXiv:2410.13056v4, the method is CMPQ and the content is what the assignment describes, so this PDF is the retitled journal version of the same arXiv record, not a misfiled paper. Index it under the page-1 title and keep the older title as an alias.

- **PDF**: `ptq/inbox/pdf/ChannelMixedPrecision.pdf` (23 pages)
- **Authors (p.1)**: Zihan Chen, Bike Xie, Jundong Li, Cong Shen
- **Affiliations (p.1)**: Department of Electrical and Computer Engineering, University of Virginia (Chen, Li, Shen); Kneron Inc. (Xie)
- **Venue (p.1)**: published in Transactions on Machine Learning Research, 06/2026; reviewed on OpenReview, https://openreview.net/forum?id=1t6sEhdLxf
- **arXiv stamp (p.1)**: arXiv:2410.13056v4 [cs.CL], 4 Jun 2026
- **Code**: none. No repository or release statement appears anywhere in the PDF. The only codebase named is the third-party GPTQ-For-LLaMA kernel (p.8, p.13), without a URL.
- **Funding (p.13)**: NSF, ONR and CCI grants plus a research grant from Kneron, Inc., the second author's employer.

## Read coverage

- 23 pages, all read in full: main text pp.1-13 (Sections 1-7 and acknowledgments), references pp.14-17 (read for citation identity only), Appendices A-D pp.18-23.
- Read twice: the page-marked text extraction, then all eight three-page PDF chunks as rendered pages. Algorithm 1, the three displayed equations, Tables 1-15 and Figures 1-7 were all checked on the rendered pages. Table numbers agree between the two sources. Bold and underline marks exist only in the rendered tables.
- Not recoverable: point values of the curves in Figures 3 and 7 (perplexity against average bits) and Figure 5 (outlier ratio), the surfaces in Figure 2 and the heatmap in Figure 6. A plotted value is quoted only where the prose or a table prints it. Statements about relative positions in a figure are marked as visual readings.
- Cross-checks against other papers use local project files only and name the file. Anything else that is not in this PDF is tagged [FROM MEMORY].

## Core problem

Weight-only PTQ methods quantize every layer to one integer width (Fig. 1a, p.2). A device with room for 2.2 bits per weight has to fall back to 2 bits (p.2). The paper says that spending the spare memory on more FP16 outliers gives marginal gains and more latency (p.2, p.3, attributed to the AWQ paper; no experiment here tests it). The one LLM-specific mixed-precision method it considers, LLM-MQ, picks one width per layer from first-order sensitivities with integer programming (Fig. 1b). The authors argue that gradients of a converged LLM are close to zero, so layers are hard to tell apart (p.2), and their own preliminary run has that strategy losing to plain 3-bit (Table 1, p.4).

Claimed fix (pp.2-3, 5-6), called CMPQ:
1. Choose the width per weight channel inside every layer, from {2, 3, 4} bits, by ranking channels on the L2-norm of their input activation. Any average between 2 and 4 bits is reached by moving the quantile threshold.
2. Quantize each channel with its own K-means codebook (non-uniform).
3. Keep 0.5% of weights in FP16: the 0.45% of channels with the largest activation norm, plus the 0.05% of individual weights with the largest K-means error.

Only forward passes are needed (p.6).

## Mathematics

The paper has three displayed equations (two unnumbered on p.4, Eq. 1 on p.20), one algorithm box and no theorem. There is no objective that the allocation is shown to minimise.

### Notation (p.5, p.20)

A linear layer is $Y = XW$ with calibration activations $X\in\mathbb{R}^{n\times d_{in}}$ and weights $W\in\mathbb{R}^{d_{in}\times d_{out}}$. A channel is the row $W_{i,:}$, the $d_{out}$ weights that multiply input feature $i$. So channel-wise means per **input** channel (a column in PyTorch's out-by-in layout). The saliency vector is $a\in\mathbb{R}^{d_{in}}$ with $a_i=\lVert X_{:,i}\rVert_2$ (p.5). $n$ is not defined. Sec. 4.5 (p.10) calls the statistic an average activation L2-norm, so some averaging over calibration samples is implied but never specified.

### Quantizers (p.4, both unnumbered)

Uniform quantization, as printed:

$$Q(W)=\mathrm{Clamp}\!\left(\frac{W_{\mathrm{FP16}}-\min(W_{\mathrm{FP16}})}{\Delta},\;0,\;2^{N}-1\right),\qquad \Delta=\frac{\max(W_{\mathrm{FP16}})-\min(W_{\mathrm{FP16}})}{2^{N}-1}$$

The printed formula has no rounding operator. With rounding it is the usual asymmetric min/max quantizer returning integer codes. It serves as the foil and as the Uniform variant of Table 10.

Non-uniform quantization of $\mathbf{x}\in\mathbb{R}^n$ with a codebook $\mathbf{q}=\{q_1,\dots,q_{2^N}\}$, as printed:

$$Q(\mathbf{x})=(Q(x_1),\dots,Q(x_n)),\qquad Q(x_i)=\min_{q_j\in\mathbf{q}}|x_i-q_j|$$

As printed this returns the distance to the nearest codeword. The intended map is $Q(x_i)=\arg\min_{q_j\in\mathbf{q}}|x_i-q_j|$ (my correction).

### Per-channel K-means (Sec. 3.2.1, p.5)

Each channel $W_{i,:}$ is clustered with $K=2^{c_i}$ centroids ($K=8$ at 3 bits) and every weight is replaced by its nearest centroid. No objective is printed. The implied one (my statement) is plain, unweighted 1-D K-means:

$$\{q^{(i)}_k\}_{k=1}^{K}=\arg\min_{q_1,\dots,q_K}\ \sum_{j=1}^{d_{out}}\ \min_{k}\ \big(W_{i,j}-q_k\big)^2,\qquad K=2^{c_i}$$

Unweighted is my inference from two statements: the method uses forward passes only (p.6), and App. C.2 (p.23) contrasts it with SqueezeLLM, which weights the clustering with gradient information. Initialisation, iteration count and library are not given.

### Allocation rule (Algorithm 1, p.5)

Input: $a$ and a target average $b\in[2,4]$. Output: $c\in\{2,3,4\}^{d_{in}}$, initialised to 3. Writing $\mathrm{qt}_p(a)$ for the $p$-quantile of the entries of $a$:

$$b>3:\quad c_i=\begin{cases}4 & a_i>\mathrm{qt}_{4-b}(a)\\ 3 & \text{otherwise}\end{cases}\qquad\qquad b<3:\quad c_i=\begin{cases}2 & a_i<\mathrm{qt}_{3-b}(a)\\ 3 & \text{otherwise}\end{cases}$$

$$b=3:\quad c_i=\begin{cases}2 & a_i<\mathrm{qt}_{0.01}(a)\\ 4 & a_i>\mathrm{qt}_{0.99}(a)\\ 3 & \text{otherwise}\end{cases}$$

The box writes the first threshold as $q\leftarrow 1-(b-3)$, which is $4-b$.

Steps the paper leaves out (my derivation):
1. **The average is exactly $b$.** For $b>3$ a fraction $b-3$ of channels is at 4 bits and the rest at 3, giving $3+(b-3)=b$. For $b<3$ a fraction $3-b$ is at 2 bits, giving $3-(3-b)=b$. At $b=3$ the 1% at 2 bits and the 1% at 4 bits cancel. Every channel of one matrix holds $d_{out}$ weights, so the channel average is the weight average.
2. **Every layer gets the same budget.** The same $b$ is applied to each weight matrix, so the model average is $b$ and no bits move between layers. This is what Fig. 1(c) (p.2) depicts as spreading the loss evenly across layers.
3. **Integer 2 and 4 bits are not mixed.** At $b=4$ the threshold is the 0-quantile (the minimum), so all channels but the minimum are 4-bit. At $b=2$ it is the 1-quantile (the maximum), so all channels but the maximum are 2-bit. Mixing happens only for $2<b<4$, and at $b=3$ it is the fixed 1%/1% swap. The 2-bit and 4-bit CMPQ results are therefore uniform-precision K-means plus outliers.
4. **Sizes.** For $d_{in}=4096$, 1% is about 41 channels, 0.45% is about 18 channels, and 0.05% of a 4096-by-4096 matrix is about 8,389 weights.

### Outlier split (Sec. 3.2.2, p.6)

- $O_{act}$: the channels of $W$ whose activation norm is in the top 0.45% of $a$, kept whole in FP16.
- $W'=W-O_{act}$. Run Algorithm 1 to get $c$, quantize $W'$ channel-wise to get a provisional $W'_q$.
- $O_q$: the entries of $W'$ at the top 0.05% of $\lvert W'-W'_q\rvert$, kept in FP16.
- $O=O_{act}+O_q$. Quantize $W-O$ again to get $W_q$. Inference uses $W_q+O$.

So K-means runs twice per channel. The stated purpose of $O_q$ is to remove the weights that pull centroids away from the bulk (p.6), selected by quantization error and not by magnitude.

Unspecified: whether the FP16 channels are excluded from the quantiles of Algorithm 1. If they are not, then at $b=3$ nearly half of the channels promoted to 4 bits (0.45 of the 1.0 percentage points) are the channels already stored in FP16, whose residual rows are zero (my observation).

### The stated justification (App. B.3, Eq. 1, p.20)

$$\Delta Y = X\,(W-\widehat W)\tag{1}$$

The paper's argument stops at this line: a weight error is modulated by its input, so strongly activated channels deserve more precision. It calls the rule a heuristic (p.20).

### Filling the gap between Eq. 1 and the rule (my derivation)

With $E=W-\widehat W$ and rows $E_{i,:}$:

$$\lVert\Delta Y\rVert_F^2=\operatorname{tr}\!\big(E^\top X^\top X E\big)=\sum_{i}\sum_{k}(X^\top X)_{ik}\,\langle E_{i,:},E_{k,:}\rangle$$

Since $(X^\top X)_{ii}=a_i^2$, dropping the cross-channel terms $i\neq k$ gives

$$\lVert\Delta Y\rVert_F^2\approx\sum_i a_i^2\,D_i(c_i),\qquad D_i(c)=\lVert W_{i,:}-Q_c(W_{i,:})\rVert_2^2$$

Consequences:
1. $a_i^2$ is the diagonal of the layer Hessian $X^\top X$ (up to GPTQ's factor 2). Ranking by $a$ is ranking by $H_{ii}$.
2. Inside one channel $a_i^2$ is a constant factor, so activation-weighted K-means equals plain K-means. With per-input-channel codebooks the activation statistic can only act across channels, through the width and the outlier choice. That is exactly where CMPQ uses it.
3. The budgeted problem is $\min_c\sum_i a_i^2D_i(c_i)$ subject to $\tfrac{1}{d_{in}}\sum_i c_i=b$, $c_i\in\{2,3,4\}$. Its greedy solution promotes the channels with the largest $a_i^2\,[D_i(3)-D_i(4)]$ and demotes those with the smallest $a_i^2\,[D_i(2)-D_i(3)]$. CMPQ's rule matches this only if the weight-side factor is the same for every channel. The paper drops that factor and never tests the product.
4. Swap test at $b=3$: pairing one promotion with one demotion lowers the proxy only if $a_{hi}^2\,[D(3)-D(4)]>a_{lo}^2\,[D(2)-D(3)]$. For a unit Gaussian with Lloyd-Max codebooks the distortions at 2, 3, 4 bits are 0.1175, 0.03454, 0.009497 [FROM MEMORY], so the ratio $[D(2)-D(3)]/[D(3)-D(4)]$ is about 3.3 and the swap pays only when $a_{hi}/a_{lo}>1.8$. The high-resolution law $D\propto2^{-2c}$ gives a ratio of 4 and a threshold of 2. This is a candidate explanation for Table 1, where swapping 1% helps and swapping 10% hurts. It is untested.

### Overhead arithmetic (Sec. 5.1, p.11)

For LLaMA2-7B (hidden size 4096), one width tag and eight FP16 centroids per channel:

$$\frac{1\times4+8\times16}{4096}\approx0.03\ \text{bits per weight}$$

With a 4-bit look-up table: $(1\times4+8\times4)/4096<0.01$, at a perplexity cost the paper computes as $(6.23-6.14)/6.14\approx1.5\%$ (Table 7).

The example covers a 3-bit channel only. General form (my derivation), with LUT entry width $L$ and tag width $m$:

$$\text{bits per weight}=\frac{1}{d_{in}}\sum_i\Big[c_i+\frac{2^{c_i}L+m}{d_{out}}\Big]+\text{outlier storage}$$

For $d_{out}=4096$, $L=16$, $m=4$ the LUT and tag term is 0.017 at $b=2$, 0.020 at 2.2, 0.032 at 3, 0.045 at 3.4 and 0.063 at 4. The paper gives no bit count for the 0.5% outliers. It says only that group size 128 yields a similar average width (p.8, citing SqueezeLLM). By SqueezeLLM's own accounting, 0.45% sparse FP16 entries add 0.22 bits (3.02 to 3.24, Table H.14 in `ptq/inbox/text/2306.07629/p022-023.txt`), about 48 bits per stored entry. On that basis 0.5% adds about 0.24 bits, and a nominal 3-bit CMPQ model is about 3.27 bits per weight (my arithmetic).

## Algorithm

Reconstructed from Sec. 3.2 (pp.5-6), Fig. 4 (p.12) and Sec. 6 (p.13):

```
input: FP16 model, calibration set (128 x 2048-token C4 segments), target average b in [2, 4]

1. forward the calibration set once; for each linear layer record X (n x d_in)
   a[i] = L2-norm of X[:, i]                      # one number per input channel
2. O_act = channels in the top 0.45% of a          # whole channels, FP16
   W1    = W - O_act
3. c     = Algorithm1(a, b)                        # bits per channel, in {2, 3, 4}
4. W1q   = K-means per channel of W1, K = 2^c[i]   # provisional pass
5. O_q   = entries of W1 in the top 0.05% of |W1 - W1q|     # FP16, sparse
6. O     = O_act + O_q
   Wq    = K-means per channel of (W - O), K = 2^c[i]       # final pass
7. store: per channel a width tag and a LUT of 2^c[i] FP16 centroids;
          per weight a c[i]-bit index; O as CSR
8. inference: split input features and weight rows by width, run one LUT matmul
   per width group, add the FP16 sparse product X O, accumulate in FP16
```

Step 8 follows Fig. 4 and Sec. 6: products of different widths are handled separately, in the manner of LLM.int8(), and the outliers go through a standard CSR kernel (p.13).

Not specified: K-means details; how $a$ is aggregated over samples; whether activations come from the FP model or from the already-quantized prefix (App. B.3, p.20, speaks of a single calibration pass, which points to the FP model); which modules count as linear layers; how the FP16 channels interact with step 3.

Cost as reported (Table 8, p.12; no asymptotic complexity is given):

| Model | Activation collection (min) | K-means (min) | SqueezeLLM (min) | GPTQ (min) | Peak mem CMPQ (GB) | Peak mem SqueezeLLM (GB) | LLM FP16 (GB) |
|---|---|---|---|---|---|---|---|
| LLaMA2-7B | 0.6 | 11 | 11.3 | 10 | 24.2 | 33 | 24.6 |
| LLaMA2-13B | 0.8 | 17 | 17.6 | 21 | 42.6 | 61 | 47.9 |

Calibration cost: 128 segments in the main runs; Table 11 shows one segment is nearly enough. Hardware and bit-width for Table 8 are not stated. See Limitations for where the comparison columns come from.

## Experimental setup

- **Models (p.7, p.8)**: main tables on OPT-2.7B, OPT-6.7B, LLaMA2-7B, LLaMA2-13B. Appendix B adds OPT-1.3B, OPT-13B, OPT-30B, LLaMA2-70B and LLaMA3-8B. Nine models in total (abstract).
- **Bit widths**: averages from 2.0 to 4.0 in steps of 0.2 (Figs. 3, 7); integer 2, 3, 4 in the tables. Per-channel widths come from {2, 3, 4} only (p.23).
- **What is quantized**: weights only. Activations stay FP16 (Fig. 4 caption, p.12). No activation or KV-cache quantization (Limitations, p.23). The paper does not say which modules are quantized or whether embeddings and the output head are left alone.
- **Granularity**: one width and one K-means codebook per input channel; FP16 centroids, or 4-bit centroids in Table 7.
- **FP16 outliers**: 0.5% of weights, split 0.45% activation-based channels and 0.05% error-based entries (p.6).
- **Calibration (p.7)**: 128 randomly selected 2048-token segments from C4. Table 4 also calibrates on WikiText-2. Seed and dataset split are not given.
- **Metrics**: perplexity on WikiText-2 and C4 (p.7); zero-shot HellaSwag and PIQA and five-shot MMLU on LLaMA2-7B (pp.10-11). Evaluation context length and the evaluation harness are not stated.
- **Baselines (p.8)**: RTN, GPTQ, AWQ, QuIP, QuIP#, GPTVQ, VPTQ (integer widths only) and LLM-MQ (mixed precision). Appendix C adds SliM-LLM and SqueezeLLM. Stated matching: GPTQ, AWQ and QuIP use group size 128; LLM-MQ keeps 0.5% FP16 outliers; CMPQ keeps 0.5%.
- **Where baseline numbers came from**: the paper never says which were re-run and which were copied. My tracing against local files is in Limitations; most integer-bit baseline entries I could check are identical to numbers printed in the SqueezeLLM, QuIP and VPTQ papers.
- **LLM-MQ**: for Table 1 the authors implemented its integer-programming allocation on top of their own non-uniform quantizer (p.4). The LLM-MQ rows of Table 2 are a different, weaker configuration (see Limitations).
- **Hardware (p.8)**: two A6000 GPUs for the main results. Latency: one A6000, 128 generated tokens, Torch CUDA profiler, single-batch kernel based on GPTQ-For-LLaMA (p.8, p.13).

## Results

All bit labels are nominal. They exclude the 0.5% FP16 outliers, the look-up tables and, for the baselines, the group-128 scale parameters.

### Table 1 (p.4): preliminary study, 3-bit average, perplexity

| Method | OPT-2.7 Wiki | OPT-2.7 C4 | OPT-6.7 Wiki | OPT-6.7 C4 |
|---|---|---|---|---|
| 3-bit | 13.45 | 14.08 | 11.48 | 12.28 |
| IntProg | 14.75 | 14.88 | 12.69 | 13.13 |
| 10%2b, 10%4b | 13.53 | 14.27 | 11.61 | 12.42 |
| 1%2b, 1%4b | 13.38 | 14.05 | 11.45 | 12.26 |

IntProg is the LLM-MQ allocation with the authors' non-uniform quantizer. The k% rows put the top k% of channels by activation norm at 4 bits and the bottom k% at 2 bits. The 1% row is identical to the final 3-bit CMPQ entries of Table 2, so these rows include the outlier handling (my inference; the text does not say). The gain of the 1% swap over uniform 3-bit is 0.07, 0.03, 0.03 and 0.02.

### Table 2 (p.7): main perplexity comparison

A dash means the paper prints no value.

| Method | Bits | OPT-2.7B Wiki | OPT-2.7B C4 | OPT-6.7B Wiki | OPT-6.7B C4 | LLaMA2-7B Wiki | LLaMA2-7B C4 | LLaMA2-13B Wiki | LLaMA2-13B C4 |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 12.47 | 13.17 | 10.86 | 11.74 | 5.47 | 6.97 | 4.88 | 6.47 |
| RTN | 2 | >100 | >100 | >100 | >100 | >100 | >100 | >100 | >100 |
| GPTQ | 2 | >100 | >100 | >100 | >100 | 36.77 | 35.7 | 13.67 | 16.45 |
| AWQ | 2 | - | - | - | - | >100 | >100 | >100 | >100 |
| QuIP | 2 | >100 | 38.07 | 22.33 | 21.62 | 27.12 | 31.33 | 10.09 | 13.13 |
| QuIP# | 2 | - | - | - | - | 12.30 | 14.80 | 7.60 | 9.57 |
| LLM-MQ | 2 | >100 | >100 | >100 | >100 | 96.61 | 85.16 | 15.69 | 17.02 |
| CMPQ | 2 | 32.46 | 28.32 | 18.63 | 18.31 | 14.37 | 15.97 | 9.14 | 11.25 |
| RTN | 3 | >100 | >100 | >100 | >100 | >100 | >100 | 10.68 | 12.50 |
| GPTQ | 3 | 17.09 | 18.14 | 14.87 | 17.13 | 6.25 | 7.97 | 6.17 | 7.06 |
| AWQ | 3 | 16.32 | 16.28 | 11.41 | 12.30 | 6.24 | 7.84 | 5.32 | 6.94 |
| QuIP | 3 | 17.44 | 15.63 | 11.51 | 13.30 | 6.80 | 7.75 | 5.65 | 7.25 |
| QuIP# | 3 | - | - | - | - | 6.19 | 7.85 | 5.34 | 6.98 |
| GPTVQ | 3 | - | - | - | - | 6.19 | 7.86 | 5.41 | 7.05 |
| VPTQ | 3 | - | - | - | - | 6.17 | 7.67 | 5.42 | 7.03 |
| LLM-MQ | 3 | 18.09 | 17.42 | 16.01 | 16.51 | 7.16 | 8.94 | 5.89 | 7.64 |
| CMPQ | 3 | 13.38 | 14.05 | 11.45 | 12.26 | 6.14 | 7.66 | 5.34 | 6.93 |
| RTN | 4 | 16.69 | 18.75 | 12.15 | 14.40 | 6.12 | 7.72 | 5.20 | 6.83 |
| GPTQ | 4 | 12.93 | 14.99 | 11.49 | 13.16 | 5.72 | 7.23 | 5.08 | 6.74 |
| AWQ | 4 | 12.73 | 13.48 | 10.93 | 11.86 | 5.72 | 7.13 | 4.98 | 6.56 |
| QuIP | 4 | 12.69 | 14.55 | 10.98 | 12.86 | 5.72 | 7.12 | 5.29 | 6.83 |
| QuIP# | 4 | - | - | - | - | 5.66 | 7.17 | 5.00 | 6.59 |
| GPTVQ | 4 | - | - | - | - | 5.68 | 7.25 | 5.68 | 7.26 |
| VPTQ | 4 | - | - | - | - | 5.64 | 7.13 | 4.96 | 6.59 |
| LLM-MQ | 4 | 13.06 | 13.70 | 11.04 | 12.22 | 5.68 | 7.22 | 4.98 | 6.58 |
| CMPQ | 4 | 12.63 | 13.33 | 10.95 | 11.83 | 5.61 | 7.10 | 4.98 | 6.55 |

Reading by the numbers, not by the bold marks:
- **2 bits**: CMPQ is best on the four OPT cells. On all four LLaMA2 cells QuIP# is better (12.30 / 14.80 and 7.60 / 9.57 against 14.37 / 15.97 and 9.14 / 11.25).
- **3 bits**: CMPQ is best in six of eight cells. AWQ is better on OPT-6.7B Wiki (11.41) and LLaMA2-13B Wiki (5.32); QuIP# ties CMPQ at 5.34 there.
- **4 bits**: CMPQ is best in six of eight cells. AWQ is better on OPT-6.7B Wiki (10.93) and VPTQ on LLaMA2-13B Wiki (4.96); AWQ and LLM-MQ tie CMPQ at 4.98.
- On LLaMA2 at 3 and 4 bits the winning margins are 0.01 to 0.03 perplexity (6.14 vs 6.17, 7.66 vs 7.67, 6.93 vs 6.94, 5.61 vs 5.64, 7.10 vs 7.12, 6.55 vs 6.56). The one large 3-bit margin, OPT-2.7B against AWQ at 16.32, rests on a suspect baseline entry (see Limitations).

### Fractional widths (Fig. 3, p.9; Fig. 7, p.22; Table 15, p.22)

Figures 3 (C4) and 7 (WikiText-2) plot CMPQ and LLM-MQ at eleven averages from 2.0 to 4.0 for the four main models, with a star for the best integer-bit baseline at 2, 3 and 4 bits. Printed values:

| Model | Dataset | CMPQ 2.0 | CMPQ 2.2 | CMPQ 3.0 | CMPQ 3.2 | Source |
|---|---|---|---|---|---|---|
| LLaMA2-7B | C4 | 15.97 | 11.11 | 7.66 | not printed | p.9, Table 2 |
| OPT-2.7B | Wiki | 32.46 | 22.03 | 13.38 | 13.12 | Table 15 |
| OPT-6.7B | Wiki | 18.63 | 16.23 | 11.45 | 11.29 | Table 15 |
| LLaMA2-7B | Wiki | 14.37 | 9.32 | 6.14 | 5.95 | Table 15 |
| LLaMA2-13B | Wiki | 9.14 | 7.33 | 5.34 | 5.21 | Table 15 |

LLM-MQ on LLaMA2-7B C4 goes from 85.16 at 2.0 bits to 16.32 at 2.2 bits (p.9). The paper describes the CMPQ step from 15.97 to 11.11 as a 30% improvement for 10% more storage (p.9). No other fractional-bit value is printed anywhere.

Visual readings, no values: the CMPQ curve lies below the LLM-MQ curve at the low widths and the two merge toward the 4-bit end; the LLM-MQ curve leaves the top of the axis at the lowest widths in the OPT and LLaMA2-7B panels; the two curves approach the 4-bit star together (the last point is also stated on p.9).

### Table 12 (p.19): additional models

| Method | Bits | OPT-1.3B Wiki | OPT-1.3B C4 | OPT-13B Wiki | OPT-13B C4 | OPT-30B Wiki | OPT-30B C4 | LLaMA2-70B Wiki | LLaMA2-70B C4 | LLaMA3-8B Wiki | LLaMA3-8B C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 14.62 | 14.72 | 10.13 | 11.2 | 9.56 | 10.69 | 3.32 | 5.52 | 6.1 | 9.2 |
| RTN | 2 | >1000 | >1000 | >1000 | >1000 | >1000 | >1000 | - | - | >1000 | >1000 |
| GPTQ | 2 | >1000 | >1000 | 372.68 | 135.48 | 71.7 | 29.59 | - | - | 210 | >1000 |
| AWQ | 2 | - | - | - | - | - | - | - | - | >1000 | >1000 |
| QuIP | 2 | 41.64 | 29.78 | 16.02 | 16.6 | 11.48 | 13.55 | - | - | 85.1 | 130 |
| CMPQ | 2 | 41.58 | 36.67 | 16.48 | 16.3 | 11.53 | 12.89 | - | - | 120 | 110 |
| RTN | 3 | >1000 | >1000 | >1000 | >1000 | >1000 | >1000 | 7.52 | 10.02 | 27.9 | 110 |
| GPTQ | 3 | 21.35 | 21.59 | 11.6 | 13.34 | 10.32 | 12.23 | 4.86 | 6.69 | 8.2 | 13.7 |
| AWQ | 3 | 16.32 | 16.28 | 10.67 | 12.61 | 9.85 | 10.96 | 3.74 | 5.81 | 8.2 | 11.6 |
| QuIP | 3 | 16.21 | 17.12 | 10.5 | 12.39 | 9.79 | 11.66 | 3.85 | 6.14 | 7.5 | 11.3 |
| CMPQ | 3 | 16.07 | 16.08 | 10.67 | 11.64 | 9.83 | 10.98 | 3.70 | 5.78 | 7.89 | 11.3 |
| RTN | 4 | 47.62 | 27.2 | 11.32 | 12.35 | 10.77 | 13.52 | 3.67 | 5.80 | 8.5 | 13.4 |
| GPTQ | 4 | 15.59 | 16.96 | 10.31 | 12.26 | 9.63 | 11.8 | 3.59 | 5.70 | 7.0 | 10.4 |
| AWQ | 4 | 14.94 | 15.04 | 10.22 | 11.28 | 9.59 | 10.75 | 3.41 | 5.58 | 6.6 | 9.4 |
| QuIP | 4 | 14.88 | 16.38 | 10.21 | 12.16 | 9.61 | 11.5 | 3.53 | 5.86 | 6.6 | 11.3 |
| CMPQ | 4 | 14.84 | 14.99 | 10.17 | 11.27 | 9.61 | 10.74 | 3.39 | 5.57 | 6.5 | 9.39 |

Reading:
- No method, CMPQ included, has a 2-bit result on LLaMA2-70B.
- **2 bits**: QuIP is better in four of eight cells (OPT-1.3B C4, OPT-13B Wiki, OPT-30B Wiki, LLaMA3-8B Wiki). On LLaMA3-8B both methods have collapsed (120 / 110 and 85.1 / 130 against FP16 6.1 / 9.2).
- **3 bits**: QuIP is better on OPT-13B Wiki (10.5), OPT-30B Wiki (9.79) and LLaMA3-8B Wiki (7.5 vs 7.89); AWQ on OPT-30B C4 (10.96 vs 10.98). CMPQ ties AWQ at 10.67 and QuIP at 11.3, and both ties are marked in CMPQ's favour.
- **4 bits**: CMPQ is best or tied in nine of ten cells, by 0.01 to 0.1; AWQ is better on OPT-30B Wiki (9.59).
- QuIP#, GPTVQ, VPTQ, LLM-MQ and SqueezeLLM do not appear in this table.
- The prose of App. B.1 says LLaMA3-7B; the table says LLaMA3-8B.

### Table 6 (p.11): LLaMA2-7B, zero-shot HellaSwag and PIQA, five-shot MMLU (accuracy)

| Method | Bits | HellaSwag | PIQA | STEM | Social | Humanities | Other | MMLU average |
|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 57.10 | 78.07 | 37.31 | 52.91 | 43.04 | 53.82 | 46.46 |
| RTN | 3 | 51.68 | 73.28 | 27.93 | 23.63 | 24.87 | 24.12 | 25.08 |
| GPTQ | 3 | 49.05 | 73.23 | 28.24 | 25.67 | 31.69 | 32.92 | 29.85 |
| AWQ | 3 | - | - | 31.74 | 36.59 | 30.86 | 38.09 | 33.98 |
| QuIP | 3 | 53.41 | 75.12 | 27.27 | 30.81 | 27.08 | 25.51 | 27.57 |
| CMPQ | 3 | 53.85 | 75.70 | 32.54 | 43.26 | 36.34 | 45.99 | 39.27 |
| RTN | 4 | 53.70 | 77.58 | 34.59 | 46.05 | 39.62 | 47.78 | 41.83 |
| GPTQ | 4 | 55.99 | 77.48 | 34.13 | 43.87 | 38.13 | 45.59 | 40.25 |
| AWQ | 4 | 56.40 | 77.31 | 36.24 | 50.31 | 41.72 | 52.22 | 44.85 |
| QuIP | 4 | 55.74 | 77.73 | 36.25 | 48.07 | 39.83 | 49.07 | 43 |
| CMPQ | 4 | 56.75 | 77.93 | 36.48 | 50.57 | 41.91 | 52.16 | 45.00 |

Reading: CMPQ leads every cell except MMLU Other at 4 bits (AWQ 52.22 against 52.16). The 3-bit MMLU gap over AWQ is large (39.27 against 33.98), yet CMPQ still loses 7.19 points to FP16 at 3 bits and 1.46 at 4 bits. There are no 2-bit or fractional-bit rows, no second model, and none of QuIP#, GPTVQ, VPTQ, LLM-MQ or SqueezeLLM.

### Table 14 (p.21): SliM-LLM, WikiText-2 perplexity, both calibrated on 128 C4 segments

| Method | Bits | LLaMA2-7B | LLaMA2-13B |
|---|---|---|---|
| SliM-LLM | 2 | 20.00 | 12.14 |
| CMPQ | 2 | 14.37 | 9.14 |
| SliM-LLM | 3 | 7.74 | 6.26 |
| CMPQ | 3 | 6.14 | 5.34 |

### Table 15 (p.22): SqueezeLLM, WikiText-2 perplexity

Memory is inference / backpropagation at batch size 1, computed with a Hugging Face tool and not measured (footnote 1, p.23).

| Model | Memory (GB) | SqzLLM 2 | CMPQ 2 / 2.2 | SqzLLM 3 | CMPQ 3 / 3.2 |
|---|---|---|---|---|---|
| OPT-2.7B | 9.88 / 19.76 | - | 32.46 / 22.03 | 13.43 | 13.38 / 13.12 |
| OPT-6.7B | 24.8 / 49.61 | - | 18.63 / 16.23 | 11.31 | 11.45 / 11.29 |
| LLaMA2-7B | 24.61 / 49.23 | 10.79 | 14.37 / 9.32 | 5.96 | 6.14 / 5.95 |
| LLaMA2-13B | 47.88 / 95.76 | 7.91 | 9.14 / 7.33 | 5.23 | 5.34 / 5.21 |

Reading: at the same nominal width SqueezeLLM is better in five of six comparisons (all but OPT-2.7B at 3 bits). CMPQ at 0.2 bits more is better in all six, by 0.01 to 0.02 at 3.2 against 3 on three of four models. The text concedes that SqueezeLLM is slightly better at equal width and puts its largest 4-bit advantage at $(5.61-5.57)/5.61=0.71\%$ (p.23).

### Table 9 (p.13): latency and peak memory, 3-bit, 128 generated tokens, one A6000

| Method | Latency 7B (s) | Latency 13B (s) | Peak mem 7B (GB) | Peak mem 13B (GB) |
|---|---|---|---|---|
| SqueezeLLM | 3.9 | 6.2 | 3.2 | 5.8 |
| CMPQ w/o Outlier | 3.84 | 6.84 | 3.58 | 6.44 |
| CMPQ | 3.96 | 6.91 | 3.59 | 6.44 |

The text reports about 11 to 12% more latency and memory at 13B and calls the 7B profile similar (p.13). My arithmetic: latency +1.5% at 7B and +11.5% at 13B; peak memory +12.2% at 7B and +11.0% at 13B. There is no FP16 row, no uniform-precision row and no row at a fractional width.

## Ablations and sensitivity

### Component ablation (Table 3, p.10), 3-bit, WikiText-2

| Model | RTN | +O_act | +Non-uniform | +Mixed-Precision | +O_q (CMPQ) |
|---|---|---|---|---|---|
| OPT-2.7B | >100 | 31.57 | 14.20 | 13.42 | 13.38 |
| LLaMA2-7B | >100 | 8.53 | 6.45 | 6.21 | 6.14 |

The authors conclude that outlier protection and non-uniform quantization matter most and that mixed precision gives a smaller direct gain (pp.9-10). The steps are cumulative in one fixed order. Measured this way the mixed-precision step is worth 0.78 on OPT-2.7B and 0.24 on LLaMA2-7B; measured on the full pipeline in Table 1 it is worth 0.07 on OPT-2.7B. Whether the +O_act column uses 0.45% or 0.5% is not stated.

### Outlier types (Table 5, p.11)

When one type is removed the other is enlarged to the full 0.5% (p.10).

| Method | Bits | OPT-2.7B Wiki | OPT-2.7B C4 | OPT-6.7B Wiki | OPT-6.7B C4 |
|---|---|---|---|---|---|
| w/o Outlier | 3 | 13.84 | 14.47 | 11.58 | 12.49 |
| w/o O_q | 3 | 13.59 | 14.28 | 11.46 | 12.36 |
| w/o O_act | 3 | 13.39 | 14.05 | 11.49 | 12.23 |
| CMPQ | 3 | 13.38 | 14.05 | 11.45 | 12.26 |
| w/o Outlier | 4 | 12.87 | 13.44 | 11.18 | 11.94 |
| w/o O_q | 4 | 12.68 | 13.38 | 10.96 | 11.85 |
| w/o O_act | 4 | 12.69 | 13.34 | 11.06 | 11.85 |
| CMPQ | 4 | 12.63 | 13.33 | 10.95 | 11.83 |

Reading:
- Removing all outliers costs 0.46 / 0.42 (OPT-2.7B) and 0.13 / 0.23 (OPT-6.7B) at 3 bits. That is far less than the +O_act step of Table 3 suggests, because there the outliers are added to uniform RTN.
- At 3 bits, error-based outliers alone (w/o O_act) tie the full method on OPT-2.7B C4 (14.05), beat it on OPT-6.7B C4 (12.23 against 12.26) and are 0.01 behind on OPT-2.7B Wiki (13.39 against 13.38). The structured channel outliers show a clear benefit only on OPT-6.7B Wiki (11.49 against 11.45).
- The text says the effect is strongest in low-bit settings (p.10), but there is no 2-bit row.

### Outlier ratio (Fig. 5, p.18)

OPT-6.7B, 3-bit, C4 perplexity against total outlier ratio, six markers from 0.0 to 0.5%. The prose says the gain flattens beyond 0.2% and presents this as room to use less storage. No values are printed; the endpoints are available from Table 5 (12.49 with no outliers, 12.26 at 0.5%). The prose says the quantization-based share is fixed at 0.5%, which conflicts with the 0.05% of Sec. 3.2.2.

### Uniform against non-uniform (Table 10, p.18)

Uniform means round-to-nearest with group size 128, with 0.5% activation-based outliers kept (p.18). Baseline is the best baseline of Tables 2 and 12.

| Method | Bits | OPT-2.7B Wiki | OPT-2.7B C4 | OPT-6.7B Wiki | OPT-6.7B C4 | OPT-13B Wiki | OPT-13B C4 |
|---|---|---|---|---|---|---|---|
| Baseline | 2 | >100 | 38.07 | 22.33 | 21.62 | 16.02 | 16.60 |
| Uniform | 2 | >100 | 80.52 | >100 | >100 | >100 | >100 |
| Non-Uniform | 2 | 32.46 | 28.32 | 18.63 | 18.31 | 16.48 | 16.30 |
| Baseline | 3 | 16.32 | 15.63 | 11.41 | 12.30 | 10.50 | 12.39 |
| Uniform | 3 | 13.49 | 14.06 | 11.41 | 12.28 | 10.42 | 11.65 |
| Non-Uniform | 3 | 13.38 | 14.05 | 11.45 | 12.26 | 10.67 | 11.64 |
| Baseline | 4 | 12.69 | 13.48 | 10.93 | 11.86 | 10.21 | 11.28 |
| Uniform | 4 | 12.63 | 13.34 | 10.91 | 11.84 | 10.19 | 11.27 |
| Non-Uniform | 4 | 12.63 | 13.33 | 10.95 | 11.83 | 10.17 | 11.27 |

Reading: K-means is decisive only at 2 bits. At 3 and 4 bits the two variants differ by at most 0.25 and the sign is mixed: Uniform is better on OPT-6.7B Wiki at 3 and 4 bits and on OPT-13B Wiki at 3 bits (10.42 against 10.67). The text first says non-uniform wins consistently and then concedes the OPT-13B case (p.18). The Uniform variant carries the group-128 scale parameters on top of the outliers, so the two rows are not at the same true bit count.

### Activation-norm criterion (Table 13, p.21), 3-bit

| Model | l-infinity | l1 | l2 |
|---|---|---|---|
| OPT-2.7B | 15.48 | 14.67 | 14.05 |
| OPT-6.7B | 14.76 | 13.23 | 12.26 |

The caption names no dataset; the l2 column equals the C4 entries of Table 2. The paper does not say whether the alternative norm also selects the FP16 channels. The spread is striking next to the other tables: with the l-infinity norm the result is worse than using no outliers at all (14.47 and 12.49, Table 5) and worse than swapping 10% of channels (14.27 and 12.42, Table 1). Promotion cannot hurt, so the damage must come from sending the wrong 1% of channels to 2 bits (my inference). The criterion is tested only at $b=3$, on two OPT models, and only against other activation norms.

### Calibration set (Table 4, p.10), 2-bit OPT

Parentheses are the paper's: mismatched-calibration perplexity minus matched-calibration perplexity on the same evaluation set.

| OPT | Calibration | QuIP Wiki | QuIP C4 | CMPQ Wiki | CMPQ C4 |
|---|---|---|---|---|---|
| 2.7B | Wiki | 32.84 | 242.69 (+204.62) | 29.62 | 27.56 (-0.76) |
| 2.7B | C4 | >1000(div) | 38.07 | 32.46 (+2.84) | 28.32 |
| 6.7B | Wiki | 22.16 | 107.56 (+85.94) | 18.86 | 18.39 (+0.08) |
| 6.7B | C4 | 22.33 (+0.17) | 21.62 | 18.63 (-0.23) | 18.31 |

Reading: CMPQ beats QuIP in all eight cells. Its largest shift with the calibration set is 2.84 (OPT-2.7B, Wiki), against 204.62 and a divergence for QuIP. Two of CMPQ's four mismatch penalties are negative, which reads as noise and not as a domain effect; the paper reports no variance to compare against. The test covers one competitor, two OPT models and 2 bits only.

### Calibration size (Table 11, p.19), LLaMA2-7B, 3-bit

| Method | Task | 1 | 2 | 5 | 10 | 20 | 100 |
|---|---|---|---|---|---|---|---|
| SqueezeLLM | Wiki | 6.41 | 6.22 | 6.20 | 6.16 | 6.16 | 6.18 |
| SqueezeLLM | C4 | 7.89 | 7.81 | 7.73 | 7.72 | 7.72 | 7.72 |
| CMPQ | Wiki | 6.18 | 6.14 | 6.16 | 6.14 | 6.14 | 6.14 |
| CMPQ | C4 | 7.71 | 7.65 | 7.66 | 7.65 | 7.65 | 7.66 |

One segment costs CMPQ 0.04 to 0.05 perplexity. The non-monotone 6.16 at five samples puts the run-to-run noise near 0.02. The paper adds that GPTQ and AWQ need more than 50 samples, citing the SqueezeLLM paper (p.18).

### Look-up table precision (Table 7, p.12), 3-bit

| Model | LUT bits | WikiText-2 | C4 |
|---|---|---|---|
| LLaMA2-7B | 4 | 6.23 | 7.71 |
| LLaMA2-7B | 16 | 6.14 | 7.66 |
| LLaMA2-13B | 4 | 5.39 | 6.95 |
| LLaMA2-13B | 16 | 5.34 | 6.93 |

How the centroids are quantized to 4 bits is not described. With the 4-bit table CMPQ falls behind VPTQ, QuIP# and GPTVQ on LLaMA2-7B Wiki (6.23 against 6.17, 6.19, 6.19 in Table 2).

### Where the bits go (Fig. 6, p.20)

Heatmap of the average width per 64-channel bin, for the attention output projection of all 32 LLaMA2-7B layers at $b=3.4$. The paper reads it as non-uniform allocation within and across layers and as selective use of the extra budget (p.20). By Algorithm 1 every one of these matrices has exactly 40% of its channels at 4 bits and 60% at 3 bits, so only the positions can differ between layers, and nothing is learned (my note). Visual reading: bins of every shade occur, many near the two ends of the 3.0 to 4.0 scale, so promoted channels cluster in contiguous blocks. For an attention output projection contiguous blocks are heads (4096 / 32 heads = 128 channels per head [FROM MEMORY]). The paper does not comment on this.

### Activation structure (Fig. 2, p.6)

Surface plots of absolute input activations for one layer of OPT-2.7B (layer 3) and one of LLaMA-2-7B (layer 30). The claim is that an outlier channel is an outlier at every token. Two layers, no statistic.

## Limitations

### Stated by the authors

- Weight-only; activation quantization is not considered (App. D, p.23).
- The width set is the discrete {2, 3, 4}; flexibility comes from mixing these, not from a continuous precision space (p.23).
- Channel-wise K-means is an offline cost that may scale poorly to very large models or to repeated re-targeting of many budgets (p.23).
- The allocation assumes the calibration set represents channel importance under the target use (p.23).
- Only the 2 to 4 bit range is studied (p.23).
- The allocation rule is a heuristic (p.20).
- At 13B, latency and peak memory are about 11 to 12% above SqueezeLLM (p.13).
- SqueezeLLM is slightly better at equal integer width (p.23).

### Mine

**Bit accounting and unmatched budgets**
1. Nominal widths hide about 0.24 bits of FP16 outliers plus 0.02 to 0.06 bits of tables (see Mathematics). The group-128 baselines carry a similar overhead, as the paper says (p.8). QuIP#, GPTVQ and VPTQ are not given a matching allowance, and the QuIP entries I could check are QuIP's own no-group numbers. The true bits per weight are never tabulated for any method.
2. The 4-bit channels need 16 centroids, not 8. The overhead example on p.11 covers the 3-bit case only.

**Baseline provenance (traced against local files; the paper is silent)**
3. LLaMA2 rows for RTN, GPTQ and AWQ in Tables 2 and 12 are identical to SqueezeLLM Table H.14 (`ptq/inbox/text/2306.07629/p022-023.txt`). RTN is the non-grouped 3.00 / 4.00-bit row. AWQ is the g128 row. GPTQ is inconsistent: g128 for 7B; the non-grouped row for 13B at 4 bits (5.08 / 6.74, where g128 is 4.96 / 6.57) and for 70B (4.86 / 6.69 and 3.59 / 5.70, where g128 is 3.88 / 5.87 and 3.42 / 5.59); and for 13B at 3 bits a mix of the non-grouped Wiki value 6.17 with the g128 C4 value 7.06 (g128 Wiki is 5.31). With the g128 values GPTQ would lead LLaMA2-13B Wiki at 3 bits (5.31 against CMPQ 5.34) and tie VPTQ for the lead at 4 bits (4.96 against CMPQ 4.98).
4. AWQ on OPT is identical to SqueezeLLM Table H.15, including its OPT-2.7B 3-bit row 16.32 / 16.28, which duplicates the OPT-1.3B row. The duplication is visible inside this PDF (Table 2 against Table 12). AWQ's own paper reports 13.58 for OPT-2.7B at INT3-g128 (`ptq/papers/AWQ.md`, Table 3), and the project's SqueezeLLM note already flags the row as a likely copy error (`ptq/papers/OutlierSuppressionPlus.md`). CMPQ's headline 3-bit margin on OPT-2.7B (13.38 against 16.32) and the Baseline row of Table 10 depend on it. Against 13.58 the margin is 0.20.
5. AWQ 4-bit on LLaMA2-7B is printed as 5.72 (as in SqueezeLLM's table), while AWQ's own Table 4 has 5.60 (`ptq/papers/AWQ.md`). Against 5.60, CMPQ's 5.61 is not the best 4-bit result.
6. GPTVQ 4-bit on LLaMA2-13B (5.68 / 7.26) nearly repeats its 7B entry (5.68 / 7.25) and is worse than GPTVQ at 3 bits (5.41 / 7.05). The VPTQ note flags the same duplicated row in VPTQ's Table 5 (`ptq/papers/VPTQ.md`), so the entry was probably inherited. The same note lists QuIP# at 2 bits on LLaMA-2 7B at 6.19 / 8.16 (context 4096 according to that note); this paper prints 12.30 / 14.80 and does not say which QuIP# configuration or context length it is.
7. QuIP on LLaMA2-70B (3.85 / 6.14, 3.53 / 5.86) equals QuIP's Table 1, whose FP16 C4 perplexity is 5.709 (`ptq/papers/2307.13304-quip.md`), while this table's FP16 row prints 5.52. The C4 columns for QuIP and for everything else are therefore on different evaluation setups. The 2- and 3-bit OPT-30B Wiki entries for GPTQ and QuIP also equal QuIP's Table 2.
8. The 2- and 3-bit LLaMA3-8B baseline entries equal, after rounding, values printed in SliM-LLM Tables 1 and 9 or in VPTQ Table 3 (`ptq/papers/SliMLLM.md`, `ptq/papers/VPTQ.md`); the VPTQ note says VPTQ took its LLaMA-3 baselines from an external study. They were probably not re-run under C4 calibration.
9. Table 8: the SqueezeLLM times 11.3 and 17.6 are the sums of SqueezeLLM Table E.6 (Fisher 0.3 / 0.6 plus K-means 11 / 17, LLaMA-1, an A100 plus a 48-core Xeon); the GPTQ column is that table's GPTQ column; the memory 33 / 61 is SqueezeLLM Table E.5 (`ptq/inbox/text/2306.07629/p016-018.txt`). CMPQ's own K-means column is also 11 / 17. The paper gives no hardware for it and does not say whether both K-means passes are included.
10. Table 9: the SqueezeLLM row is identical to SqueezeLLM Table C.1's standard-CSR-kernel row at 0.45% sparsity for LLaMA-1 (`ptq/inbox/text/2306.07629/p013-015.txt`). The same table lists 1.7 s / 2.6 s with SqueezeLLM's balanced kernel and 1.5 s / 2.4 s with no sparsity. If the setups are comparable, CMPQ without outliers (3.84 s / 6.84 s) is about 2.6 to 2.9 times slower than dense SqueezeLLM.
11. Table 11 pits CMPQ with 0.5% outliers against SqueezeLLM without outliers: the SqueezeLLM row is SqueezeLLM Table E.7 (`ptq/inbox/text/2306.07629/p019-021.txt`; its values are the dense-only 3.02-bit ones of Table H.14; one cell differs, 6.17 there against 6.16 here). With 0.45% sparsity SqueezeLLM reports 5.96 / 7.51, better than CMPQ's 6.14 / 7.66. The two SqueezeLLM configurations appear unlabelled inside this PDF: 6.18 in Table 11 and 5.96 in Table 15 for the same model and width.
12. The paper says GPTQ and AWQ need more than 50 calibration samples (p.18). AWQ's own paper claims 16 sequences suffice (`ptq/papers/AWQ.md`, Fig. 8a).

**No variance**
13. No seeds, repeats or confidence intervals anywhere. Calibration sampling and K-means are both stochastic. Table 11 shows about 0.02 of noise and Table 4 shows sign flips up to 0.76 at 2 bits. Most LLaMA2 wins at 3 and 4 bits are 0.01 to 0.03.

**Evaluation scope**
14. Perplexity carries almost every claim. The only task results are one model at 3 and 4 bits, without the strongest baselines and without any fractional width. The headline use case, fractional widths, has no downstream result at all.
15. Fractional widths are compared with LLM-MQ only. The LLM-MQ rows of Table 2 differ from the IntProg rows of Table 1 for the same models and width (18.09 / 17.42 against 14.75 / 14.88 on OPT-2.7B; 16.01 / 16.51 against 12.69 / 13.13 on OPT-6.7B), so two LLM-MQ configurations exist. The 2-bit value quoted for the curve (85.16) is the Table 2 one, so Figs. 3 and 7 compare CMPQ with the weaker configuration and confound allocation granularity with the quantizer. Table 1, at $b=3$ on two OPT models, is the only like-for-like test of channel-wise against layer-wise allocation.
16. No comparison with the obvious alternative use of 0.2 extra bits: more FP16 outliers on an integer-bit model. The paper asserts this is inferior (p.2) without running it. SqueezeLLM's own 2-bit numbers on LLaMA2-7B go from 35.49 to 13.64 with 0.1% sparsity and to 10.79 with 0.45% (Table F.10 in `ptq/inbox/text/2306.07629/p019-021.txt`), a steep gain for about 0.2 bits.
17. Calibration and one of the two test sets are both C4, and the main fractional-bit figure is on C4. Splits are not stated. Only activation norms are taken from the calibration data, so the leakage risk is small, but it is not addressed.
18. Table 6's RTN row is hard to reconcile with Table 2: RTN at 3 bits has perplexity above 100 on LLaMA2-7B, yet scores 51.68 on HellaSwag and 73.28 on PIQA, above GPTQ. The RTN configuration probably differs between the tables.
19. In both LLaMA2 panels of Figs. 3 and 7 the 2-bit star sits above the CMPQ marker (visual reading), although Table 2 has QuIP# below CMPQ at 2 bits. The stars therefore omit QuIP#, and the remark that LLM-MQ at 2.2 bits (16.32) beats the best integer baseline (p.9) fails against QuIP#'s 14.80.

**Claims the tables do not support**
20. Superior integer-bit performance (abstract, p.13): not at 2 bits on LLaMA2 (QuIP#, Table 2; SqueezeLLM, Table 15), and at 3 and 4 bits the margins are within plausible noise. Against SqueezeLLM's published numbers CMPQ is behind almost everywhere (see Relation).
21. The mixed-precision idea itself contributes 0.02 to 0.07 perplexity at $b=3$ (Table 1) and nothing at $b=2$ and $b=4$ (Algorithm 1). The integer-bit results are a K-means-plus-outliers result.
22. SqueezeLLM needing twice the memory (p.23) comes from a calculator estimate (Table 15). The paper's own Table 8 implies 1.36 to 1.43 times (33 against 24.2; 61 against 42.6). The removal of a 100% compute overhead (p.23) is not in Table 8 either: CMPQ's total time is 11.6 and 17.8 minutes against 11.3 and 17.6.
23. The 24.6 GB labelled FP16 for a 7B model is about twice the FP16 footprint other project sources report (12.7 GB for Vicuna-7B FP16 in SqueezeLLM Table H.16; 14.9 GB for LLaMA2-7B in `ptq/papers/LLM-Mixed.md`, Table 6), so it is probably not an FP16 measurement.
24. Sec. 6 (p.13) attributes the 13B overhead to the higher-precision path for protected weights and to mixed-precision metadata. The row without outliers has the same overhead (6.84 s, 6.44 GB), so the protected-weight path is not the cause. Peak memory at 7B is 12% higher as well, although the text calls that profile similar. Outliers add only 0.01 GB at 7B, which does not fit CSR storage of 0.5% of the weights (about 0.2 GB by SqueezeLLM's Table H.16 difference).
25. Robustness to calibration data is inferred in Sec. 4.2 (p.8) from a table that uses one calibration set. The supporting evidence is Table 4 only.
26. The statement that CMPQ beats all baselines on the downstream tasks (p.11) fails in one cell (MMLU Other, 4 bits).
27. Table 3 against Table 5: CMPQ without $O_q$ is 13.42 in Table 3 and 13.59 in Table 5 for OPT-2.7B Wiki at 3 bits. The outlier share may differ (0.45% against 0.5%), but more FP16 should not be worse. Unexplained.
28. Wording: the allocation is called continuous (p.3, p.7) and learned (p.20); it is a quantile threshold over three discrete widths.

**Method and deployment gaps**
29. The weight side of the sensitivity is ignored (Mathematics, consequence 3), and the criterion is validated only at $b=3$.
30. Every layer and module type gets the same average. Cross-layer allocation is excluded by design and never compared.
31. No latency at any fractional width, where the product splits into two large groups, and no comparison with a uniform-precision kernel. The practical-deployment claim rests on one 3-bit table.
32. The remark in App. B.1 (p.19) that group-128 overhead outgrows CMPQ's as models grow applies to the tables only; the 0.5% outlier cost does not shrink with model size.

**Bottom line (mine)**: the solid findings are that (a) a per-channel threshold on activation norm gives a smooth perplexity curve between 2 and 4 bits with one forward pass and almost no calibration data, and (b) channel-wise allocation beats layer-wise integer programming at 3 bits with the same quantizer. The integer-bit comparison tables are not reliable enough to rank CMPQ against AWQ, GPTQ or SqueezeLLM.

## Relation to other work in this project

**SqueezeLLM** (note filed as `ptq/papers/OutlierSuppressionPlus.md`; `ptq/papers/SqueezeLLM.md` is actually QLoRA). CMPQ is closest to SqueezeLLM: per-channel K-means codebooks plus about 0.5% FP16 values. Differences: no Fisher weighting; codebooks per input channel, where SqueezeLLM uses one per output channel; outliers chosen by activation norm and K-means error, where SqueezeLLM uses weight magnitude and Fisher sensitivity; and the per-channel width. Using SqueezeLLM's printed numbers with 0.45% or 0.5% sparsity (Tables H.14, H.15, `ptq/inbox/text/2306.07629/p022-023.txt`) against this paper's Tables 2 and 12, Wiki / C4:

| Model | CMPQ 3-bit | SqueezeLLM 3-bit | CMPQ 4-bit | SqueezeLLM 4-bit |
|---|---|---|---|---|
| OPT-1.3B | 16.07 / 16.08 | 15.76 / 15.84 | 14.84 / 14.99 | 14.83 / 14.94 |
| OPT-2.7B | 13.38 / 14.05 | 13.43 / 13.88 | 12.63 / 13.33 | 12.60 / 13.30 |
| OPT-6.7B | 11.45 / 12.26 | 11.31 / 12.18 | 10.95 / 11.83 | 10.92 / 11.83 |
| OPT-13B | 10.67 / 11.64 | 10.54 / 11.57 | 10.17 / 11.27 | 10.22 / 11.26 |
| OPT-30B | 9.83 / 10.98 | 9.77 / 10.93 | 9.61 / 10.74 | 9.61 / 10.72 |
| LLaMA2-7B | 6.14 / 7.66 | 5.96 / 7.51 | 5.61 / 7.10 | 5.57 / 7.08 |
| LLaMA2-13B | 5.34 / 6.93 | 5.23 / 6.82 | 4.98 / 6.55 | 4.96 / 6.54 |
| LLaMA2-70B | 3.70 / 5.78 | 3.63 / 5.73 | 3.39 / 5.57 | 3.39 / 5.57 |

SqueezeLLM is better in 15 of 16 cells at 3 bits and in 11 of 16 at 4 bits (four ties, one CMPQ win). What CMPQ adds is the absence of a backward pass and the fractional widths, not accuracy at integer widths. SqueezeLLM Table D.3 (`ptq/inbox/text/2306.07629/p016-018.txt`) also gives a useful contrast: uniform RTN plus 0.45% magnitude and sensitivity outliers reaches 26.58 on LLaMA-2 7B at 3 bits, while this paper's RTN plus activation-channel outliers reaches 8.53 (Table 3). Channel-structured activation outliers do far more for a uniform quantizer than element-wise ones, if the two RTN setups are comparable.

Other notes:

- **AWQ** (`ptq/papers/AWQ.md`). AWQ's Table 1 shows that keeping 0.1 to 1% of channels chosen by activation magnitude in FP16 recovers most of the 3-bit loss, then rejects mixed precision as hardware-unfriendly and uses scaling instead. CMPQ takes the rejected route (FP16 channels plus 4-bit channels) and accepts a split kernel. AWQ's statistic is the mean absolute activation, an l1-type norm; CMPQ's Table 13 has l1 clearly worse than l2 for its purpose.
- **OWQ** (`ptq/papers/OWQ.md`). OWQ keeps whole weak columns in FP16, ranked by $\lambda_j\lVert\Delta W_{:,j}\rVert_2^2$ with $\lambda_j=H_{jj}$. CMPQ's $O_{act}$ is the same structure ranked by $\sqrt{H_{jj}}$ alone; the weight-error factor that OWQ keeps is exactly the factor CMPQ drops. CMPQ's $O_q$ reintroduces weight error, but element-wise and without the activation weight.
- **SliM-LLM** (`ptq/papers/SliMLLM.md`). SliM-LLM mixes N-1, N, N+1 bits over groups of 128 consecutive columns with equal counts, so the average stays an integer. CMPQ works per channel and one-sidedly, which is what produces fractional averages. Both find that pairing low and high widths is delicate (CMPQ Table 1, 10% swap). This paper's SliM-LLM numbers (Table 14, C4 calibration) are far worse than SliM-LLM's own WikiText2-calibrated ones: 20.00 / 12.14 against 16.01 / 9.41 at 2 bits, and 7.74 / 6.26 against 6.24 / 5.26 at 3 bits. The 3-bit 7B value 7.74 equals the C4 perplexity SliM-LLM prints for that model in its own Table 9; worth checking before citing Table 14.
- **LLM-MQ**. No note exists in the project; `ptq/papers/LLM-Mixed.md` is QUIK. This paper's LLM-MQ numbers are its own runs in two configurations (limitation 15). The SliM-LLM note lists different LLM-MQ values again, with uncertain column alignment.
- **QUIK** (`ptq/papers/LLM-Mixed.md`). QUIK also keeps outlier input-feature columns in FP16, selected by the l-infinity norm of activations. CMPQ's Table 13 finds l-infinity the worst of three norms for width allocation. The settings differ (QUIK is W4A4), but the choice of norm is now a contested detail.
- **AMQ** (`ptq/papers/AMQ.md`). AMQ searches one width from {2, 3, 4} per layer and reaches fractional averages that way. It criticises within-layer schemes, naming SliM-LLM, LLM-MQ and CMPQ, for irregular memory access and latency. CMPQ's Table 1 says layer-wise allocation loses to uniform 3-bit; AMQ's premise is that a better search makes layer-wise allocation work. The two papers disagree, and neither runs the other's method.
- **BAQ** (`ptq/papers/BAQ.md`). BAQ derives per-column widths by reverse water-filling with $c_{ij}\propto\text{range}^2/[H^{-1}]_{nn}$, which contains both the weight term and the Hessian term. CMPQ is a three-level thresholded version of the same idea with the weight term removed.
- **Q-Palette** (`ptq/papers/Q-Palette.md`). Q-Palette reaches fractional rates with fractional-rate quantizers and an optimal per-layer allocation. CMPQ reaches them by mixing integer widths within a layer. These are alternative answers to the same budget problem.
- **GuidedQuant** (`ptq/papers/GuidedQuant.md`). Its LNQ quantizer is a layer-wise non-uniform scalar quantizer with error-aware assignment. CMPQ's K-means ignores the layer objective inside a channel, which is justified only under the diagonal approximation derived above.
- **Survey coverage**: the project's survey note records that the survey's Table 3 has CMPQ rows at 4 and 3 bits that were not transcribed (`ptq/papers/QuantizationSurvey.md`).

## Open questions and research hooks

1. **Distortion-aware ranking.** Rank channels by $a_i^2\,[D_i(c)-D_i(c+1)]$ with the measured K-means distortions, against $a_i$ alone, at $b$ from 2.2 to 3.8. The distortions are a by-product of the provisional K-means pass, so the test is nearly free.
2. **Global budget.** Pool all channels of the model and allocate by marginal gain under one budget, against the equal per-layer budget. This tests the premise of Fig. 1(c) and connects to AMQ's layer-wise search.
3. **Promotion without demotion at 3 bits.** Table 13 implies that demoting the wrong 1% of channels costs more than 1 perplexity point. Measure 1% promoted and none demoted (average 3.01) against the 1%/1% swap, and measure the overlap of the bottom-1% sets under the three norms.
4. **Swap threshold.** Check the prediction that a 2-for-4 swap pays only when the activation-norm ratio exceeds about 1.8: histogram $a$ per layer and locate the swap fraction where the proxy $\sum_i a_i^2D_i$ turns upward. Compare with the observed sign change between 1% and 10% in Table 1.
5. **True bit-rate curves.** Recompute every method at its real bits per weight (outliers, tables, tags, group scales) and plot perplexity against that. In particular: CMPQ at about 3.27 against SqueezeLLM at 3.24.
6. **How to spend 0.2 bits.** At 2 bits plus 0.2, compare three uses of the same storage: promoting 20% of channels to 3 bits (CMPQ), more FP16 channels, and more sparse FP16 entries. The paper asserts the first is best; SqueezeLLM's sparsity sweep suggests the question is open.
7. **Seeds.** Five seeds for calibration sampling and K-means on LLaMA2-7B at 3 bits would settle whether the 0.01 to 0.03 margins of Table 2 mean anything.
8. **Calibration prefix.** Compute $a$ on the quantized prefix instead of the FP model at 2.0 to 2.4 bits, where activations drift most, and see whether the ranking changes.
9. **Head structure.** Fig. 6 suggests the promoted channels of the attention output projection cluster by head. Test head-wise or block-wise width assignment, which would make the split kernel contiguous and cheap.
10. **Latency at fractional widths.** Measure tokens per second and peak memory at 2.4, 3.0 and 3.4 bits against a uniform-precision LUT kernel, with channels pre-sorted by width, to test AMQ's irregular-access objection.
11. **Downstream at fractional widths.** MMLU drops 7.2 points at 3 bits (Table 6). Does 3.2 to 3.6 bits recover it faster than perplexity suggests?
12. **Layer-aware codebooks.** Add GPTQ-style error feedback across input channels after the codebooks are fixed, or LNQ-style assignment, and see whether the cross-channel terms dropped in the derivation matter at 2 bits.
13. **Synthetic calibration.** One segment is nearly enough (Table 11). Test whether random-token or self-generated text gives the same channel ranking.

## Reproducibility

- **Given**: calibration set and size (128 segments of 2048 tokens from C4, p.7); outlier shares (0.45% and 0.05%, p.6); Algorithm 1 with its 1st and 99th percentile thresholds at $b=3$ (p.5); $K=2^{c}$ centroids per channel (p.5); FP16 or 4-bit look-up tables (p.11); width set {2, 3, 4}; grid of averages 2.0 to 4.0 in steps of 0.2 (Figs. 3, 7); two A6000 GPUs (p.8); latency protocol (p.8, p.13).
- **Missing**: random seeds; K-means initialisation, iterations and implementation; how the activation norm is aggregated over tokens and samples; FP or quantized-prefix activations; the set of quantized modules; treatment of the FP16 channels in Algorithm 1; evaluation context length, dataset splits and task harness; the 4-bit table quantizer; the two LLM-MQ configurations; which baselines were re-run; hardware and scope of the K-means timing.
- **Code**: no link in the PDF.
- **Runtime (Table 8, p.12)**: activation collection 0.6 min (7B) and 0.8 min (13B); K-means 11 and 17 min; peak memory 24.2 and 42.6 GB. No figures for the OPT models, for 70B, or per bit-width.
- **Checkable anchors**: Table 1's 1% row must reproduce Table 2's 3-bit CMPQ row; Table 7's 16-bit rows must reproduce Table 2; Table 13's l2 column must reproduce Table 2's C4 column. All three hold in the PDF.
