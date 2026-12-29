# QLLM: Accurate and Efficient Low-Bitwidth Quantization for Large Language Models

- **PDF**: `ptq/inbox/pdf/QLLM.pdf` (title on p.1 matches the paper named in the task and the filename)
- **Authors (p.1)**: Jing Liu (1,2,*), Ruihao Gong (2,3), Xiuying Wei (2,4), Zhiwei Dong (2,5), Jianfei Cai (1), Bohan Zhuang (1,†). * work done during an internship at SenseTime Research; † corresponding author (footnotes, p.1)
- **Affiliations (p.1)**: (1) ZIP Lab, Monash University; (2) SenseTime Research; (3) Beihang University; (4) School of Computer and Communication Sciences, EPFL; (5) University of Science and Technology Beijing
- **Venue (running head, p.1 and every page)**: conference paper at ICLR 2024
- **arXiv stamp (p.1 margin)**: arXiv:2310.08041v3 [cs.CL], 6 Apr 2024
- **Code (abstract, p.1)**: said to be available at ZIP Lab and ModelTC. Both names are hyperlinks; no URL is printed. [FROM MEMORY] github.com/ziplab/QLLM and github.com/ModelTC/QLLM.

## Read coverage

- 23 pages. Main text pp.1-9 (Sections 1-6, Figure 1, Tables 1-4, Eqs. 1-6); acknowledgments and references pp.10-13; appendix pp.14-23 (Sections A-R, Eqs. A-D, Algorithm 1, Figures A-D, Tables A-P). All 23 pages read; references (pp.10-13) skimmed as a list.
- How: page-marked text (`ptq/inbox/text/QLLM.txt`) for all pages, plus the rendered three-page chunk PDFs for pp.1-9 and pp.13-23, which is every page carrying an equation, table, algorithm box, code listing or figure. Pp.10-12 (acknowledgments, references) were read from text only.
- I read the chunk PDFs under `ptq/inbox/text/2310.08041/`, not `ptq/inbox/pdf/QLLM.pdf` itself. The chunk index covers pp.1-23 with no gap.
- Table numbers were transcribed from the text layer and checked against the rendered pages. I recomputed every Avg. column in Tables 1, 2, 4, A, D-H, K, O, P; all agree with their rows to rounding.
- Not recoverable: data values in Figure 1 (p.2), Figures B and C (p.22) and Figure D (p.23). Only axis ticks and legends are printed. I report tick ranges and the authors' prose, never curve values.
- Extraction hazard: for Figure 1 the text layer lists the three panels' y-ticks in an order that does not follow the panels. The mapping used below is from the rendered page.
- [FROM MEMORY] marks anything not in the PDF. "My derivation", "my arithmetic", "my reading" mark my own work.

## Core problem

Setting: weight-and-activation PTQ of LLaMA at low bit-width (W4A4, also W6A6 and W4A8) with uniform MinMax quantizers, per-channel for weights and per-token for activations (pp.4, 7).

What fails without the method (pp.2-4):
- A few activation channels carry values far larger than the rest; the paper speaks of outliers 50 times larger than other channels (p.2). They set the quantization range, so the bulk of the values gets very few levels (p.2).
- Existing remedies move magnitude from an activation channel into the weights of the same channel by an equivalent transformation. Per the authors the gradient-free versions (SmoothQuant, Outlier Suppression, OS+) relieve extreme outliers only partly (Figure 1b, p.2) and the gradient-based version (OmniQuant) has unstable gradients (pp.2, 4). No experiment in the paper shows the gradient instability; it is asserted.
- Clipping is not pursued: the authors cite LLM-QAT's finding that full-range MinMax beats clipping for LLMs because outliers matter (p.3).
- Per-channel activation quantization parameters would also work but need special kernels and add inference cost (p.4).
- The usual recovery step, block-wise reconstruction that tunes all quantized weights (OS+, OmniQuant, ZeroQuant), is expensive in time and GPU memory at LLM scale (p.2).

Claimed fix, two parts:
1. **Adaptive channel reassembly (CR)**, gradient-free (Sec. 4.1). Split each outlier channel into T equal sub-channels (channel disassembly, CD; exact). Then merge pairs of similar ordinary channels to return to the original width (channel assembly, CA; approximate). One threshold θ per layer decides which channels are split and how far; it is picked by grid search on the layer output error after quantization.
2. **Efficient error correction (EEC)**, gradient-based (Sec. 4.2). Freeze the quantized model, learn rank-r additive factors per projection so that the output of a window of consecutive Attention-FFN blocks matches full precision, then merge the factors into the weights and quantize again, so inference is unchanged.

Headline claim (abstract, p.1): 4-bit LLaMA-2-70B quantized in under 10 hours on one A100-80G, 7.89 points above the previous best method in average accuracy over five zero-shot tasks.

## Mathematics

The paper has no theorem, lemma or proof. The method rests on one exact identity (Eq. 3), one approximation (Eq. 4), one distance (Eq. 5) and one search objective (Eq. 6).

Assumptions the method needs, as stated by the authors: outliers sit in the same channels for all inputs, so split and merge indices can be fixed offline from calibration data (pp.4, 6); an LLM layer is wide enough that some channels are similar enough to merge (p.5); outlier information must be kept rather than clipped (pp.3, 4).

### Notation and quantizer (Sec. 3, p.4)

Linear layer in row-vector form, no bias term (Eq. 1):

$$y_k=\sum_{i=1}^{M}x_iW_{ik},\qquad x\in\mathbb{R}^{M},\ W\in\mathbb{R}^{M\times N},\ y\in\mathbb{R}^{N}$$

$M$ input channels (rows of $W$), $N$ output channels.

Uniform $b$-bit quantizer for weights and activations (Eq. 2):

$$X_q=\mathrm{quant}(X)=\mathrm{clamp}\!\left(\left\lfloor\frac{X}{\alpha}\right\rceil+\beta,\;0,\;2^{b}-1\right),\qquad \alpha=\frac{\max(X)-\min(X)}{2^{b}-1},\qquad \beta=-\left\lfloor\frac{\min(X)}{\alpha}\right\rceil$$

$\alpha$ is the step, $\beta$ the zero-point, $\lfloor\cdot\rceil$ round-to-nearest. This is asymmetric MinMax with no clipping parameter. Eq. 2 returns the integer code; dequantization $\alpha(X_q-\beta)$ is implied wherever the paper writes $\mathrm{quant}(X)\,\mathrm{quant}(W)$ (my reading). Statistics are per channel for weights and per token for activations (p.7). The paper does not say which weight axis a channel is; I assume per output channel (column $k$) below.

### Why one outlier channel breaks 4-bit per-token quantization (my derivation)

Take one token whose ordinary channels lie in $[-a,a]$ and one channel at $50a$ (the factor named on p.2). The range is $R=51a$, the step $\alpha=51a/(2^{b}-1)$, and the ordinary interval of width $2a$ spans $2a/\alpha=2(2^{b}-1)/51$ steps:

| $b$ | $\alpha$ | steps across $[-a,a]$ |
|---|---|---|
| 4 | $3.40a$ | 0.59 |
| 6 | $0.81a$ | 2.47 |
| 8 | $0.20a$ | 10.0 |

At 4 bits every ordinary channel collapses onto one or two codes; at 6 bits it has about three; at 8 bits about eleven. This matches the paper's remarks that outliers matter less at 6 bits and that 8 bits is treated as solved (p.8).

### Channel disassembly, CD (Sec. 4.1.1, pp.4-5)

Assume channel $M$ is the outlier. Replace it by $T$ copies of $x_M/T$ and duplicate its weight row $T$ times (Eq. 3):

$$y_k=\sum_{i=1}^{M-1}x_iW_{ik}+\underbrace{\frac{x_M}{T}W_{Mk}+\cdots+\frac{x_M}{T}W_{Mk}}_{T\ \text{times}}$$

This equals Eq. 1 exactly and adds $T-1$ channels to input and weight. The split count comes from an outlier threshold $\theta$ (p.5, unnumbered):

$$T=\left\lceil\frac{\max(|x_M|)}{\theta}\right\rceil$$

Channels with $\max|x_i|\le\theta$ get $T=1$ and are untouched.

My derivation, bound after splitting: $T-1<\max|x_M|/\theta\le T$ gives $\max|x_M|/T\in\big(\theta\,(T-1)/T,\ \theta\big]$. Every channel's calibration maximum is at most $\theta$ after disassembly, and a split channel stays above $\theta/2$.

### What disassembly does to the error (my derivation)

Let the token row have multiplicities $T_i$ ($T_i=1$ for ordinary channels), step $\alpha$ before and $\alpha'$ after. The $T_i$ copies of channel $i$ are equal, so they get the same rounding error $e'_i$, $|e'_i|\le\alpha'/2$. With exact weights the output error is

$$\tilde y_k-y_k=\sum_i T_i\,e'_i\,W_{ik}$$

so original channel $i$ is effectively quantized with step $T_i\alpha'$. The copies do not average their noise; it adds coherently.

One-sided idealisation: all values non-negative, minimum near 0, a single outlier $x_M$, largest other value $a$. Then $\alpha=x_M/(2^{b}-1)$ and $\alpha'=\max(x_M/T,\,a)/(2^{b}-1)$.
- Ordinary channels: the step shrinks by $x_M/\max(x_M/T,a)$. That factor is $T$ while $x_M/T\ge a$ and saturates at $x_M/a$ beyond.
- Outlier channel: effective step $T\alpha'=\max(x_M,\,Ta)/(2^{b}-1)\ge\alpha$, with equality while $x_M/T\ge a$.

So splitting sharpens every ordinary channel and costs the outlier nothing until its sub-channels fall below the ordinary range. Splitting further ($\theta<a$) gains nothing for ordinary channels and makes the outlier coarser. In this idealisation the best threshold is $\theta\approx a$ before any merging error is counted. The paper motivates the trade-off only through merging error (p.5).

Weight side: duplicated rows change no per-output-channel min or max, so each copy is quantized exactly as the original row and $\sum_t (x_M/T)\,e^{W}_{Mk}=x_M e^{W}_{Mk}$. The weight-error term is unchanged (under my per-output-channel assumption).

Contrast with scale migration: $x_MW_{Mk}=(x_M/s)(sW_{Mk})$ with $s=T$ has the same activation side, but multiplies weight row $M$ by $T$, which can stretch the range of every output column it touches. Disassembly realises the factor $T$ as a multiplicity (a sum over $T$ identical channels) instead of a weight multiplication. Activation side identical, weight side untouched, price $T-1$ extra channels.

### Channel assembly, CA (Sec. 4.1.2, p.5)

After disassembly the width is $M+T-1$. To return to $M$, merge pairs of similar channels by averaging the activations and summing the weight rows (Eq. 4):

$$x_iW_{ik}+x_jW_{jk}\approx\frac{x_i+x_j}{2}\,(W_{ik}+W_{jk})$$

Distance used to pick pairs (Eq. 5), with $\|\cdot\|_2$ the $\ell_2$ norm:

$$D(i,j)=\left\|\frac{x_i(W_{ik}-W_{jk})}{2}+\frac{x_j(W_{jk}-W_{ik})}{2}\right\|_2^2$$

My derivation, the step the paper skips. Residual of Eq. 4:

$$x_iW_{ik}+x_jW_{jk}-\tfrac12(x_i+x_j)(W_{ik}+W_{jk})=\tfrac12\,(x_i-x_j)(W_{ik}-W_{jk})$$

The expression inside Eq. 5 is the same quantity, so $D(i,j)$ is exactly the squared norm of the merging error. If the norm runs over calibration tokens and output channels (the paper does not say), the residual is a rank-one matrix and the distance factorises:

$$D(i,j)=\tfrac14\,\big\|X_{:,i}-X_{:,j}\big\|_2^2\;\big\|W_{i:}-W_{j:}\big\|_2^2$$

A merge is lossless if either the two activation columns or the two weight rows coincide. The paper says only that the distance accounts for differences in both activations and weights (p.5).

Pair selection is bipartite soft matching borrowed from token merging (p.5, Appendix A p.14): split channels into two sets A and B of about equal size; link each channel in A to its closest channel in B; keep the $T-1$ closest links; merge linked channels by Eq. 4; concatenate the sets. In the pseudo-code A is the even-indexed channels and B the odd-indexed ones (Figure A, p.16).

Sub-channels created by disassembly are excluded from merging; the stated reason is their importance for accuracy (p.5). My derivation of why the rule is necessary: the copies have identical activations and identical weight rows, so $D=0$ among them and a similarity search would choose them first. Merging all $T$ copies (mean activation, summed weights) yields activation $x_M/T$ with weight $T\,W_{M:}$, which is exactly scale migration with $s=T$. The exclusion rule is what stops CD from collapsing back into SmoothQuant-style scaling.

### Adaptive reassembly (Sec. 4.1.3, pp.5-6)

Small $\theta$ means large $T$, fewer outliers and more merging error; large $\theta$ means little merging and surviving outliers (p.5). $\theta$ is chosen per layer by minimising the output error between the original layer and the reassembled, quantized layer. For attention, with $Q=XW_Q$, $K=XW_K$, $V=XW_V$, $X\in\mathbb{R}^{L\times M}$, reassembled input $\hat X$ and weights $\hat W_Q,\hat W_K,\hat W_V$, and $\tilde Q=\mathrm{quant}(\hat X)\,\mathrm{quant}(\hat W_Q)$, likewise $\tilde K,\tilde V$ (Eq. 6, p.6):

$$\theta^{*}=\arg\min_{\theta}\ \Big\|\mathrm{Softmax}(QK^{\top})\,V-\mathrm{Softmax}(\tilde Q\tilde K^{\top})\,\hat V\Big\|_F^{2}$$

Notes:
- As printed the second term uses $\hat V$, which is never defined; the text defines $\tilde V$. Presumably a typo for $\tilde V$ (my reading).
- One $\hat X$ feeds $W_Q,W_K,W_V$, so the three projections share one $\theta$ and one set of split and merge indices.
- The objective for an FFN layer is not written. Presumably $\|XW-\mathrm{quant}(\hat X)\,\mathrm{quant}(\hat W)\|_F^2$ (my reading).
- Heads, the $1/\sqrt{d}$ factor, the causal mask and rotary embeddings do not appear in Eq. 6.
- Both terms start from the same original input $X$, so as written the search is local to the layer and sees no error from earlier layers (my reading).

Grid (Algorithm 1, p.15): with $m\in\mathbb{R}^{M}$ the per-channel maxima, for $p=1,\dots,P$

$$\theta_p=\min(m)+\frac{p}{P}\,\big(\max(m)-\min(m)\big)$$

and the $\theta_p$ with the smallest Eq. 6 loss is kept. $P$ is never given a value in the paper.

My observations on the grid: at $p=P$, $\theta=\max(m)$, every $T_i=1$ and nothing is reassembled, so the candidate set always contains plain quantization and the chosen configuration cannot be worse than it on the calibration data. The grid is linear between $\min(m)$ and $\max(m)$; if the largest channel is 50 times the ordinary range, thresholds near the ordinary range are reached only when $P$ is of order 50 or more.

Inconsistency in Algorithm 1: it defines $n=\sum_{i=1}^{M}\lceil\max(|x_i|)/\theta\rceil$ as the total number of sub-channels and then asks for the $n$ most similar pairs. Since $n\ge M$, the number of merges that restores width $M$ is $n-M$; the main text merges $T-1$ pairs for one outlier (p.5). I use $n-M$.

The channel expansion ratio $\gamma$ of Tables 2, D, M is not defined by a formula. My reading: $\gamma=(n-M)/M$.

### Folding into a preceding linear layer (Appendix B, p.14)

If layer $l-1$ is linear with $W^{l-1}\in\mathbb{R}^{C\times M}$, disassembly rewrites its output columns and the current layer's input rows (Eqs. A, B):

$$W^{l-1}_{:i}=\begin{cases}W^{l-1}_{:i}&i\le M-1\\[2pt] W^{l-1}_{:M}/T&\text{otherwise}\end{cases}\qquad W^{l}_{i:}=\begin{cases}W^{l}_{i:}&i\le M-1\\[2pt] W^{l}_{M:}&\text{otherwise}\end{cases}$$

and merging channel $j$ into $i$ is (Eqs. C, D):

$$W^{l-1}_{:i}=\frac{W^{l-1}_{:i}+W^{l-1}_{:j}}{2},\qquad W^{l}_{i:}=W^{l}_{i:}+W^{l}_{j:}$$

My check: the new columns of $W^{l-1}$ produce $x_M/T$ in each new channel and the duplicated rows of $W^{l}$ sum them back, which is Eq. 3; averaging two columns of $W^{l-1}$ produces $(x_i+x_j)/2$ and the summed rows give the right side of Eq. 4. When the preceding operation is not linear (the paper's example is layer normalization) the same operations run as explicit disassembly and assembly layers at inference, with indices fixed offline (pp.6-7).

### Efficient error correction, EEC (Sec. 4.2, p.6)

Add $A\in\mathbb{R}^{M\times r}$, $B\in\mathbb{R}^{r\times N}$ to each projection layer:

$$Y=\mathrm{quant}(X)\,\mathrm{quant}(W)+\mathrm{quant}(X)\,AB$$

Only $A,B$ are trained, by minimising the reconstruction error between full-precision and quantized outputs of the Attention-FFN block. Because few parameters are trained, several consecutive blocks are tuned together against the output of the last one (multi-block reconstruction). After training only $\mathrm{quant}(W+AB)$ is stored. Reconstruction is sequential, not parallel, so later windows see the error of earlier, already merged ones (p.6).

The paper prints no loss for EEC. My formalisation, for window $g$ of $K$ consecutive blocks with composition $F_g$:

$$\min_{\{A_\ell,B_\ell\}_{\ell\in g}}\ \Big\|F_g^{\mathrm{FP}}(X_g)-F_g^{q}\big(X_g^{q};\{A_\ell,B_\ell\}\big)\Big\|^{2}$$

Not stated: the norm, whether the quantized branch is fed the quantized-prefix output $X_g^{q}$ (implied by the sequential argument), whether windows overlap, how $A,B$ are initialised, and how gradients pass the rounding in downstream quantizers.

My arithmetic: trainable parameters are $r(M+N)$ per projection against $MN$; for a square $d\times d$ projection and $r=4$ that is $8/d$ of the weights (0.195% at $d=4096$; that width for LLaMA-7B is [FROM MEMORY]).

My reading of the merge: $\mathrm{quant}(W+AB)$ re-rounds onto the grid, so a correction entry below half a step survives only if it flips a rounding decision, and the per-channel min and max of Eq. 2 move with $W+AB$. The trained model used the unquantized product $AB$, so the stored model is not the trained one. The authors acknowledge the extra error (p.6) and measure it in Tables I-K. The last window's merge error has no later window to absorb it.

## Algorithm

Reconstructed from Secs. 4.1-4.2, Appendix A, Algorithm 1 (p.15) and Sec. 5 (p.8). The $n-M$ count and the names are mine.

```
inputs: FP model; calibration set (128 sequences x 2048 tokens, WikiText2);
        bit-widths; grid size P (value not given); rank r = 4; window K = 4 blocks

Stage 1: adaptive channel reassembly (no gradients)
for each reassembly site (input of every linear projection except the attention output projection):
    m_i   <- max over calibration tokens of |x_i|, per input channel
    best  <- (inf, None)
    for p in 1..P:
        theta <- min(m) + (p/P) * (max(m) - min(m))
        T_i   <- ceil(m_i / theta)                      # 1 = leave channel alone
        split:  channel i -> T_i copies of x_i / T_i; duplicate weight row i T_i times     (Eq. 3)
        merge:  among channels that are not copies, split into sets A, B;
                link each channel in A to its nearest in B under D(i,j)                    (Eq. 5)
                keep the (sum_i T_i - M) closest links;
                merged activation = mean, merged weight row = sum                          (Eq. 4)
        loss  <- || FP output - output with quant(X_hat), quant(W_hat) ||_F^2              (Eq. 6)
        if loss < best.loss: best <- (loss, theta)
    apply the split and merge for best.theta; store T_i and merge pairs as fixed indices

Stage 2: efficient error correction (gradients, low-rank only)
attach A (M x r), B (r x N) to every projection:  Y = quant(X) quant(W) + quant(X) A B
for each window of K consecutive Attention-FFN blocks, in order:
    train A, B to match the FP output of the window's last block
        (AdamW, linear LR decay, lr 5e-4, 10 epochs, batch size 1)
    W <- quant(W + A B)        # merge; later windows see the merged model
```

Inference: split and merge indices are fixed. Where the preceding layer is linear they are folded into weights (Appendix B); otherwise extra disassembly and assembly layers run at inference, implemented with a Triton kernel (pp.6-7).

Cost as given:
- No asymptotic complexity is given. The paper says the main cost of reassembly is the pairwise distances for assembly and that bipartite matching avoids computing all pairs (p.6).
- My estimate: for width $M'$ after splitting, bipartite matching evaluates about $M'^2/4$ distances instead of about $M'^2/2$, so it halves the count but stays quadratic in width, and the matching is redone for each of the $P$ thresholds.
- Calibration: 128 x 2048 tokens (p.8). EEC is 10 epochs at batch size 1, i.e. 1,280 optimizer steps per window (my arithmetic).
- Measured totals: 1.05 / 1.79 / 9.05 GPU hours for LLaMA-2-7B / 13B / 70B on one A100-80G (Table N, p.21). EEC alone: 1.05 h and 18.91 GB for LLaMA-1-7B at 4 blocks (Table H, p.19); 7.77 h and 47.71 GB for LLaMA-1-65B at 4 blocks (Table 4, p.9).
- Whether the reassembly search time is included in these hours is not stated. The Table N figure for LLaMA-2-7B (1.05) equals the EEC-only time for LLaMA-1-7B in Table H (1.05).

## Experimental setup

- **Models**: LLaMA-1 7B/13B/30B/65B and LLaMA-2 7B/13B/70B (p.7); LLaMA-2-7B-Chat and 13B-Chat for one comparison (Appendix F, p.16). No other architecture.
- **Bit-widths**: W6A6, W4A4, plus W4A8. 8-bit is excluded because SmoothQuant is regarded as lossless there (pp.7-8). The paper notes W6A6 has limited hardware support (p.8).
- **What is quantized**: all weights and intermediate activations except the Softmax output, which stays full precision (p.7). The KV cache is not discussed. Whether embeddings and the output head count among the weights is not stated.
- **Granularity**: per-channel weights, per-token activations, uniform asymmetric MinMax (Eq. 2, p.4; p.7). No clipping.
- **Where reassembly is applied**: before all linear projection layers except the attention output projection (p.8). Figures B-D name three sites: MSA input, FFN up-projection input, FFN down-projection input.
- **Calibration**: 128 randomly sampled sequences of length 2048 from WikiText2, following OmniQuant (p.8). The split is not stated. Seeds are not stated.
- **EEC**: rank 4, 10 epochs, batch size 1, windows of 4 Attention-FFN blocks, AdamW with linear LR decay, lr 5e-4 (1e-4 for LLaMA-2-70B) (p.8).
- **Evaluation**: perplexity on WikiText2, PTB, C4; zero-shot accuracy on PIQA, ARC-e, ARC-c, HellaSwag, WinoGrande with the LM Evaluation Harness (pp.7-8). Tables 1 and A print WikiText2 and C4 only; PTB appears in the ablations.
- **Baselines and where their numbers come from** (p.8):
  - SmoothQuant (SQ) and OS+: reproduced by the authors with per-channel weights and per-token activations. The SmoothQuant migration strength and the OS+ settings are not given. OS+ perplexity is missing for C4 everywhere, for LLaMA-1-65B W6A6 and for all of LLaMA-2 (Tables 1, A).
  - OmniQuant: source not stated. LLaMA-2-70B is the authors' own run with the learnable equivalent transformation switched off on queries, keys, values and attention output because of grouped-query attention (footnote of Table A, p.15).
  - LLM-QAT and LLM-QAT+SQ: accuracy only, LLaMA-1-7B W4A4 only, one-decimal values; source not stated.
- **Hardware**: training on one A100-80G (p.8). Throughput on RTX 3090, one GPU for 7B and two for 13B, using W4A4 kernels from the QUIK codebase and AutoGPTQ CUDA kernels for weight-only (p.9, Table 3).

## Results

Avg. columns are the paper's. W16A16 is full precision. A dash is a dash in the paper.

### Table 1 (p.7), LLaMA-1

| Model | Bits | Method | Wiki2 | C4 | PPL Avg. | PIQA | ARC-e | ARC-c | HellaSwag | Winogrande | Acc. Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-7B | W16A16 | - | 5.68 | 7.08 | 6.38 | 77.37 | 52.48 | 41.38 | 72.99 | 66.93 | 62.23 |
| | W6A6 | SQ | 6.15 | 7.61 | 6.88 | 76.65 | 53.11 | 40.10 | 71.52 | 61.88 | 60.65 |
| | W6A6 | OS+ | 5.90 | - | - | 76.82 | 51.35 | 41.13 | 71.42 | 65.98 | 61.34 |
| | W6A6 | OmniQuant | 5.96 | 7.43 | 6.70 | 77.09 | 51.89 | 40.87 | 71.61 | 65.03 | 61.30 |
| | W6A6 | QLLM | 5.89 | 7.34 | 6.62 | 77.26 | 52.02 | 41.04 | 71.40 | 65.19 | 61.38 |
| | W4A8 | QLLM | 5.96 | 7.49 | 6.73 | 76.17 | 50.84 | 40.02 | 70.75 | 66.22 | 60.80 |
| | W4A4 | SQ | 52.85 | 104.35 | 78.60 | 49.80 | 30.40 | 25.80 | 27.40 | 48.00 | 36.28 |
| | W4A4 | LLM-QAT | - | - | - | 51.50 | 27.90 | 23.90 | 31.10 | 51.90 | 37.26 |
| | W4A4 | LLM-QAT+SQ | - | - | - | 55.90 | 35.50 | 26.40 | 47.80 | 50.60 | 43.24 |
| | W4A4 | OS+ | 40.32 | - | - | 62.73 | 39.98 | 30.29 | 44.39 | 52.96 | 46.07 |
| | W4A4 | OmniQuant | 11.26 | 14.51 | 12.89 | 66.15 | 45.20 | 31.14 | 56.44 | 53.43 | 50.47 |
| | W4A4 | QLLM | 9.65 | 12.29 | 10.97 | 68.77 | 45.20 | 31.14 | 57.43 | 56.67 | 51.84 |
| 1-13B | W16A16 | - | 5.09 | 6.61 | 5.85 | 79.05 | 59.84 | 44.62 | 76.22 | 70.09 | 65.96 |
| | W6A6 | SQ | 5.50 | 7.03 | 6.27 | 77.80 | 56.36 | 42.58 | 75.11 | 68.11 | 63.99 |
| | W6A6 | OS+ | 5.37 | - | - | 78.29 | 56.90 | 43.09 | 75.09 | 69.22 | 64.52 |
| | W6A6 | OmniQuant | 5.28 | 6.84 | 6.06 | 78.40 | 57.28 | 42.91 | 75.82 | 68.27 | 64.54 |
| | W6A6 | QLLM | 5.28 | 6.82 | 6.05 | 77.91 | 57.70 | 42.92 | 75.02 | 69.14 | 64.54 |
| | W4A8 | QLLM | 5.33 | 6.91 | 6.12 | 78.29 | 57.03 | 42.75 | 74.46 | 68.35 | 64.18 |
| | W4A4 | SQ | 79.35 | 120.24 | 99.80 | 55.55 | 34.51 | 26.71 | 41.56 | 48.70 | 41.41 |
| | W4A4 | OS+ | 53.64 | - | - | 63.00 | 40.32 | 30.38 | 53.61 | 51.54 | 47.77 |
| | W4A4 | OmniQuant | 10.87 | 13.78 | 12.33 | 69.69 | 47.39 | 33.10 | 58.96 | 55.80 | 52.99 |
| | W4A4 | QLLM | 8.41 | 10.58 | 9.50 | 71.38 | 47.60 | 34.30 | 63.70 | 59.43 | 55.28 |
| 1-30B | W16A16 | - | 4.10 | 5.98 | 5.04 | 80.09 | 58.92 | 45.39 | 79.21 | 72.77 | 67.28 |
| | W6A6 | SQ | 5.37 | - | - | 77.14 | 57.61 | 42.91 | 78.07 | 69.92 | 65.13 |
| | W6A6 | OS+ | 4.48 | - | - | 80.14 | 58.92 | 45.05 | 77.96 | 71.98 | 66.81 |
| | W6A6 | OmniQuant | 4.38 | 6.22 | 5.30 | 79.81 | 58.79 | 45.22 | 78.95 | 72.21 | 67.00 |
| | W6A6 | QLLM | 4.30 | 6.17 | 5.24 | 79.65 | 58.08 | 44.11 | 78.38 | 73.24 | 66.69 |
| | W4A8 | QLLM | 4.40 | 6.22 | 5.31 | 79.11 | 57.87 | 44.62 | 78.03 | 72.22 | 66.37 |
| | W4A4 | SQ | 399.65 | 245.87 | 322.76 | 50.16 | 28.11 | 26.71 | 31.97 | 51.14 | 37.62 |
| | W4A4 | OS+ | 112.33 | - | - | 67.63 | 46.17 | 34.30 | 54.32 | 52.64 | 51.01 |
| | W4A4 | OmniQuant | 10.33 | 12.49 | 11.41 | 71.21 | 49.45 | 34.47 | 64.65 | 59.19 | 55.79 |
| | W4A4 | QLLM | 8.37 | 11.51 | 9.94 | 73.83 | 50.67 | 38.40 | 67.91 | 58.56 | 57.87 |
| 1-65B | W16A16 | - | 3.56 | 5.62 | 4.59 | 80.85 | 58.75 | 46.25 | 80.73 | 77.11 | 68.74 |
| | W6A6 | SQ | 4.00 | 6.08 | 5.04 | 77.97 | 54.67 | 44.62 | 77.51 | 72.61 | 65.48 |
| | W6A6 | OS+ | - | - | - | 79.67 | 55.68 | 45.22 | 78.03 | 73.95 | 66.51 |
| | W6A6 | OmniQuant | 3.75 | 5.82 | 4.79 | 81.01 | 58.12 | 46.33 | 79.91 | 75.69 | 68.21 |
| | W6A6 | QLLM | 3.73 | 5.80 | 4.77 | 80.14 | 57.79 | 45.05 | 79.74 | 74.59 | 67.46 |
| | W4A8 | QLLM | 3.78 | 8.82 | 6.30 | 80.14 | 58.59 | 46.42 | 79.71 | 74.66 | 67.90 |
| | W4A4 | SQ | 112.02 | 118.96 | 115.49 | 61.81 | 40.15 | 32.08 | 46.19 | 50.83 | 46.21 |
| | W4A4 | OS+ | 32.60 | - | - | 68.06 | 43.98 | 35.32 | 50.73 | 54.30 | 50.48 |
| | W4A4 | OmniQuant | 9.17 | 11.28 | 10.23 | 71.81 | 48.02 | 35.92 | 66.81 | 59.51 | 56.41 |
| | W4A4 | QLLM | 6.87 | 8.98 | 7.93 | 73.56 | 52.06 | 39.68 | 70.94 | 62.9 | 59.83 |

### Table A (p.15), LLaMA-2

| Model | Bits | Method | Wiki2 | C4 | PPL Avg. | PIQA | ARC-e | ARC-c | HellaSwag | Winogrande | Acc. Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-7B | W16A16 | - | 5.47 | 6.97 | 6.22 | 76.82 | 53.62 | 40.53 | 72.87 | 67.25 | 62.22 |
| | W6A6 | SQ | 6.37 | 7.84 | 7.11 | 75.57 | 53.62 | 39.93 | 71.76 | 66.14 | 61.40 |
| | W6A6 | OS+ | - | - | - | 76.22 | 52.74 | 40.70 | 71.89 | 65.19 | 61.35 |
| | W6A6 | OmniQuant | 5.87 | 7.48 | 6.68 | 76.77 | 52.90 | 40.61 | 71.86 | 64.09 | 61.25 |
| | W6A6 | QLLM | 5.72 | 7.31 | 6.52 | 77.48 | 52.99 | 39.33 | 71.38 | 65.98 | 61.43 |
| | W4A8 | QLLM | 5.91 | 7.50 | 6.71 | 76.11 | 51.73 | 39.33 | 71.27 | 65.59 | 60.81 |
| | W4A4 | SQ | 101.77 | 93.21 | 97.49 | 60.17 | 35.23 | 27.13 | 37.08 | 49.57 | 41.84 |
| | W4A4 | OS+ | - | - | - | 63.11 | 39.10 | 28.84 | 47.31 | 51.3 | 45.93 |
| | W4A4 | OmniQuant | 14.61 | 18.39 | 16.50 | 65.94 | 43.94 | 30.80 | 53.53 | 55.09 | 49.86 |
| | W4A4 | QLLM | 11.75 | 13.26 | 12.51 | 67.68 | 44.40 | 30.89 | 58.45 | 56.59 | 51.60 |
| 2-13B | W16A16 | - | 4.88 | 6.47 | 5.68 | 78.84 | 57.91 | 44.28 | 76.63 | 69.85 | 65.50 |
| | W6A6 | SQ | 5.19 | 6.77 | 5.98 | 78.29 | 57.41 | 43.86 | 75.02 | 66.93 | 64.30 |
| | W6A6 | OS+ | - | - | - | 78.29 | 59.13 | 43.34 | 75.37 | 67.56 | 64.74 |
| | W6A6 | OmniQuant | 5.14 | 6.74 | 5.94 | 78.56 | 57.11 | 43.60 | 75.36 | 68.35 | 64.60 |
| | W6A6 | QLLM | 5.08 | 6.71 | 5.90 | 78.78 | 58.29 | 43.77 | 75.10 | 68.43 | 64.87 |
| | W4A8 | QLLM | 5.17 | 6.78 | 5.98 | 78.67 | 57.11 | 41.89 | 75.33 | 68.75 | 64.35 |
| | W4A4 | SQ | 29.82 | 44.08 | 36.95 | 62.30 | 40.28 | 30.72 | 42.24 | 49.96 | 45.10 |
| | W4A4 | OS+ | - | - | - | 64.47 | 41.46 | 32.17 | 59.30 | 51.38 | 49.76 |
| | W4A4 | OmniQuant | 12.28 | 14.64 | 13.46 | 69.80 | 47.22 | 33.79 | 59.34 | 55.49 | 53.13 |
| | W4A4 | QLLM | 9.09 | 11.13 | 10.11 | 70.46 | 48.48 | 34.39 | 62.80 | 55.41 | 54.31 |
| 2-70B | W16A16 | - | 3.32 | 5.52 | 4.42 | 81.01 | 59.68 | 47.95 | 80.87 | 76.95 | 69.29 |
| | W6A6 | SQ | 3.69 | 5.88 | 4.79 | 79.87 | 57.32 | 45.65 | 79.01 | 74.03 | 67.18 |
| | W6A6 | OS+ | - | - | - | 79.33 | 59.09 | 47.18 | 79.46 | 75.06 | 68.02 |
| | W6A6 | OmniQuant* | 3.71 | 5.91 | 4.81 | 80.20 | 60.27 | 46.84 | 80.55 | 76.01 | 68.77 |
| | W6A6 | QLLM | 3.55 | 5.76 | 4.66 | 80.63 | 59.01 | 45.99 | 79.64 | 75.37 | 68.13 |
| | W4A8 | QLLM | 3.60 | 5.76 | 4.68 | 80.79 | 58.59 | 47.44 | 79.42 | 75.77 | 68.40 |
| | W4A4 | SQ | 26.01 | 34.61 | 30.31 | 64.09 | 41.84 | 32.00 | 54.21 | 51.07 | 48.64 |
| | W4A4 | OS+ | - | - | - | 66.16 | 42.72 | 34.90 | 56.93 | 52.96 | 50.73 |
| | W4A4 | OmniQuant* | 41.10 | 54.33 | 47.72 | 52.99 | 31.14 | 23.89 | 33.88 | 52.01 | 38.78 |
| | W4A4 | QLLM | 7.00 | 8.89 | 7.95 | 74.27 | 50.59 | 37.2 | 71.62 | 59.43 | 58.62 |

\* no learnable equivalent transformation on queries, keys, values or attention output, because it is incompatible with grouped-query attention in LLaMA-2-70B (table footnote and pp.14-16). The authors attribute OmniQuant's collapse at W4A4 to this partial transformation.

### Reading the main tables (my arithmetic)

W4A4:

| Model | QLLM minus OmniQuant, acc. avg | Wiki2, QLLM vs OmniQuant | FP16 minus QLLM, acc. avg |
|---|---|---|---|
| 1-7B | +1.37 | 9.65 vs 11.26 | 10.39 |
| 1-13B | +2.29 | 8.41 vs 10.87 | 10.68 |
| 1-30B | +2.08 | 8.37 vs 10.33 | 9.41 |
| 1-65B | +3.42 | 6.87 vs 9.17 | 8.91 |
| 2-7B | +1.74 | 11.75 vs 14.61 | 10.62 |
| 2-13B | +1.18 | 9.09 vs 12.28 | 11.19 |
| 2-70B | +19.84 vs OmniQuant*, +7.89 vs OS+ | 7.00 vs 41.10 | 10.67 |

- The numbers quoted in the text check out: 3.42 on LLaMA-1-65B (p.8), 8.6 over LLM-QAT+SQ on LLaMA-1-7B (51.84 minus 43.24, p.8), 7.89 on LLaMA-2-70B (58.62 minus 50.73).
- W4A4 remains 9 to 11 accuracy points below FP16 on every model, and WikiText2 perplexity is 1.65 to 2.15 times FP16.
- Individual W4A4 cells where OmniQuant is ahead: Winogrande on 1-30B (59.19 vs 58.56) and on 2-13B (55.49 vs 55.41).
- W6A6: QLLM has lower perplexity than OmniQuant in every available cell except a tie on 1-13B WikiText2 (5.28 vs 5.28). On average accuracy QLLM is ahead on 1-7B, 2-7B, 2-13B, tied on 1-13B, and behind on 1-30B (66.69 vs 67.00), 1-65B (67.46 vs 68.21) and 2-70B (68.13 vs 68.77, against the restricted OmniQuant*). On 1-30B OS+ (66.81) is also ahead. The paper's own bold marks OmniQuant in those three rows.
- W4A8 has QLLM rows only, no baseline. It sits 0.84 to 1.78 accuracy points below FP16.
- Oddity: 1-65B W4A8 C4 is 8.82, against 5.80 at W6A6 and 8.98 at W4A4, while its WikiText2 is 3.78. The printed average (6.30) is consistent with 8.82. Not commented on.
- Oddity: on 1-7B W4A4 the OmniQuant and QLLM rows have identical ARC-e (45.20) and ARC-c (31.14).

### Table B (p.17), chat models, 4-bit, GPT-4 as judge

80 Vicuna-benchmark questions, both presentation orders, 160 trials (pp.16-17).

| Model | Case | Former win | Tie | Former lost |
|---|---|---|---|---|
| LLaMA-2-7B-Chat | QLLM vs OmniQuant | 137 | 19 | 4 |
| LLaMA-2-13B-Chat | QLLM vs OmniQuant | 116 | 24 | 20 |

No comparison against FP16.

### Table 3 (p.8) and Table M (p.20), throughput in tokens/s

One 2048-token segment, RTX 3090, one GPU for 7B and two for 13B. Table 3 is the subset FP16 / W8A8 / W4A16 / W4A4 / QLLM (6385 and 3730).

| Method | CD | CA | Adaptive | γ | 1-7B | 1-13B |
|---|---|---|---|---|---|---|
| FP16 | | | | - | 3252 | 1910 |
| W8A8 | | | | - | 5676 | 3179 |
| W4A16 | | | | - | 5708 | 2026 |
| W4A4 | | | | - | 6667 | 3873 |
| W4A4 | yes | | | 0.01 | 6322 | 3728 |
| W4A4 | yes | | | 0.05 | 6315 | 3725 |
| W4A4 | yes | | | 0.1 | 6310 | 3678 |
| W4A4 | yes | yes | | 0.01 | 6365 | 3731 |
| W4A4 | yes | yes | | 0.05 | 6334 | 3728 |
| W4A4 | yes | yes | | 0.1 | 6318 | 3681 |
| W4A4 (QLLM) | yes | yes | yes | - | 6385 | 3730 |

- Text claim (p.9): about 4% extra cost over plain W4A4 and 1.96 times FP16. Check: 6385/6667 = 0.958 and 6385/3252 = 1.963 on 7B; 3730/3873 = 0.963 and 3730/1910 = 1.953 on 13B.
- My arithmetic: adding assembly to disassembly raises throughput by 0.68% / 0.30% / 0.13% on 7B and 0.08% on 13B at each γ. Every reassembled row is 3.7 to 5.4% below plain W4A4, whatever the γ and with or without assembly.
- The Table M caption explains an OOM label that does not occur in the table.

### Table L (p.20), Bit-Operation count, LLaMA-1-7B, batch 1

| Sequence length | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| FP16 | 875.52T | 1,766.40T | 3,604.48T | 7,493.12T |
| INT8 | 231.58T | 467.64T | 952.56T | 1976.16T |
| QLLM | 231.58T+1.07M | 467.64T+2.14M | 952.56T+4.28M | 1976.16T+8.56M |

This is for an 8-bit QLLM (p.20), a configuration with no accuracy result anywhere in the paper. Units T and M are not defined.

### Table N (p.21), quantization time in GPU hours, one A100-80G

| Model | OmniQuant | QLLM |
|---|---|---|
| LLaMA-2-7B | 1.98 | 1.05 |
| LLaMA-2-13B | 3.46 | 1.79 |
| LLaMA-2-70B | 14.52 | 9.05 |

Ratios 1.89, 1.93, 1.60 (my arithmetic); the text quotes the largest (p.21). The bit-width of these runs is not stated in the table.

### Figures

- Figure 1 (p.2): channel-wise maximum and minimum of the input activations of one linear layer of LLaMA-65B; which layer is not stated. x-axis ticks 0 to 20000. y-axis ticks: (a) pre-trained, -600 to 200; (b) after SmoothQuant, -100 to 50; (c) after channel reassembly, -40 to 20.
- Figures B, C (p.22): searched expansion ratio per block for MSA, FFN.up_proj and FFN.down_proj, 4-bit LLaMA-1-7B (y ticks 0.00 to 0.08) and LLaMA-1-13B (y ticks 0.00 to 0.10). Authors' reading: the search gives higher ratios to shallow MSA layers and to the deep FFN down-projection (pp.21-22). No numeric summary is printed.
- Figure D (p.23): channel-wise max and min of the inputs to MSA, up-projection and down-projection at blocks 1, 4, 22, 32 of LLaMA-1-13B. The down-projection panels at blocks 22 and 32 have y ticks reaching ±50 and ±100; the ticks of all other panels stay within ±10.

## Ablations and sensitivity

### Components of channel reassembly, Table 2 (p.8)

4-bit LLaMA-1-13B, every row with EEC. CP is channel pruning in place of assembly. With a fixed γ, θ is set from γ (p.8); the exact rule is not given.

| Config | γ | Wiki2 | PTB | C4 | Avg. |
|---|---|---|---|---|---|
| CD | 0.00 | 189.35 | 539.59 | 303.45 | 344.13 |
| CD | 0.01 | 8.31 | 14.44 | 10.74 | 11.16 |
| CD | 0.03 | 8.01 | 13.52 | 10.27 | 10.60 |
| CD | 0.05 | 7.85 | 13.38 | 10.13 | 10.45 |
| CD | 0.07 | 7.81 | 13.35 | 10.11 | 10.42 |
| CD + CA | 0.01 | 8.68 | 15.16 | 11.12 | 11.65 |
| CD + CA | 0.03 | 8.72 | 14.99 | 11.03 | 11.58 |
| CD + CA | 0.05 | 8.95 | 15.34 | 11.29 | 11.86 |
| CD + CA | 0.07 | 9.39 | 15.98 | 11.84 | 12.40 |
| CD + CP | 0.01 | 8.98 | 16.34 | 11.37 | 12.23 |
| CD + CP | 0.03 | 9.51 | 18.29 | 12.7 | 13.50 |
| CD + CP | 0.05 | 9.60 | 18.11 | 13.4 | 13.70 |
| CD + CP | 0.07 | 11.23 | 21.61 | 19.79 | 17.54 |
| CD + CA + Adaptive | - | 8.41 | 14.38 | 10.58 | 11.12 |

My reading:
- Disassembly alone, with the extra channels kept, is the most accurate configuration (10.42 at γ = 0.07). The adaptive CD+CA result (11.12) equals CD-only at γ = 0.01 (11.16) and is 0.52 to 0.70 worse than CD-only at γ of 0.03 or more. The authors describe adaptive as nearly lossless against CD-only (p.9).
- With assembly at a fixed γ, more splitting hurts beyond γ = 0.03 (11.58, then 11.86, 12.40): merging error overtakes the outlier gain. The per-layer adaptive threshold beats the best fixed γ by 0.46.
- Assembly beats pruning at every γ, and the gap widens (12.23 vs 11.65 up to 17.54 vs 12.40).

### Disassembly with and without EEC, Table D (p.17)

W4A4 LLaMA-1-13B.

| CD | EEC | γ | Wiki2 | PTB | C4 | Avg. |
|---|---|---|---|---|---|---|
| | | - | 1702.34 | 1853.58 | 1159.41 | 1571.78 |
| yes | | 0.01 | 19.34 | 45.36 | 23.25 | 29.32 |
| yes | yes | 0.01 | 8.31 | 14.44 | 10.74 | 11.16 |
| yes | | 0.03 | 12.11 | 24.73 | 14.38 | 17.07 |
| yes | yes | 0.03 | 8.01 | 13.52 | 10.27 | 10.60 |
| yes | | 0.05 | 11.4 | 23.53 | 13.62 | 16.18 |
| yes | yes | 0.05 | 7.85 | 13.38 | 10.13 | 10.45 |
| yes | | 0.07 | 11.13 | 23.47 | 13.45 | 16.02 |
| yes | yes | 0.07 | 7.81 | 13.35 | 10.11 | 10.42 |

Splitting channels worth 1% extra width takes WikiText2 perplexity from 1702.34 to 19.34 with no training. EEC alone on the same model reaches 189.35 (Table 2, γ = 0.00). Returns from γ flatten quickly (19.34, 12.11, 11.4, 11.13).

### Reassembly against other gradient-free outlier handling, Table E (p.18)

No EEC for any method. CR is channel reassembly.

| Model | Bits | Method | PIQA | ARC-e | ARC-c | HellaSwag | Winogrande | Avg. |
|---|---|---|---|---|---|---|---|---|
| 1-7B | W6A6 | SQ | 76.65 | 53.11 | 40.10 | 71.52 | 61.88 | 60.65 |
| | W6A6 | OS+ | 76.82 | 51.35 | 41.13 | 71.42 | 65.98 | 61.34 |
| | W6A6 | CR | 76.88 | 52.31 | 40.87 | 71.37 | 64.33 | 61.15 |
| | W4A4 | SQ | 49.80 | 30.40 | 25.80 | 27.40 | 48.00 | 36.28 |
| | W4A4 | OS+ | 62.73 | 39.98 | 30.29 | 44.39 | 52.96 | 46.07 |
| | W4A4 | CR | 66.92 | 42.55 | 32.34 | 54.31 | 50.04 | 49.23 |
| 1-13B | W6A6 | SQ | 77.80 | 56.36 | 42.58 | 75.11 | 68.11 | 63.99 |
| | W6A6 | OS+ | 78.29 | 56.90 | 43.09 | 75.09 | 69.22 | 64.52 |
| | W6A6 | CR | 78.02 | 56.69 | 42.41 | 74.70 | 70.01 | 64.37 |
| | W4A4 | SQ | 55.55 | 34.51 | 26.71 | 41.56 | 48.70 | 41.41 |
| | W4A4 | OS+ | 63.00 | 40.32 | 30.38 | 53.61 | 51.54 | 47.77 |
| | W4A4 | CR | 67.57 | 43.77 | 31.48 | 60.78 | 56.04 | 51.93 |

At W6A6 OS+ is ahead of CR on both models. At W4A4 CR leads OS+ by 3.16 and 4.16. CR alone is below OmniQuant at W4A4 (49.23 vs 50.47; 51.93 vs 52.99, Table 1); EEC then adds 2.61 and 3.35 points (my arithmetic). Only 7B and 13B are tested.

### Block-wise reconstruction error, Table C (p.17)

Average over the network on the calibration set: LLaMA-1-7B 4.71 without CR, 2.74 with; LLaMA-1-13B 7.67 without, 1.71 with. The error definition, units and bit-width are not given.

### EEC against tuning the quantized weights directly (TQW)

Table 4 (p.9), 4-bit LLaMA-1-65B:

| Blocks per window | Method | Wiki2 | PTB | C4 | Avg. | Time (GPU h) | Memory (GB) |
|---|---|---|---|---|---|---|---|
| 1 | TQW | 6.34 | 17.61 | 9.56 | 11.17 | 12.16 | 30.84 |
| 1 | EEC | 8.31 | 13.77 | 10.76 | 10.95 | 7.79 | 19.00 |
| 2 | TQW | 6.25 | 11.18 | 8.56 | 8.66 | 12.13 | 52.45 |
| 2 | EEC | 7.62 | 11.47 | 9.39 | 9.49 | 7.79 | 28.60 |
| 4 | TQW | - | - | - | - | - | OOM |
| 4 | EEC | 6.87 | 11.36 | 8.98 | 9.07 | 7.77 | 47.71 |

Table H (p.19), 4-bit LLaMA-1-7B:

| Blocks per window | Method | Wiki2 | PTB | C4 | Avg. | Time (GPU h) | Memory (GB) |
|---|---|---|---|---|---|---|---|
| - | CR only | 14.12 | 25.30 | 16.58 | 18.67 | - | - |
| 1 | TQW | 10.10 | 16.19 | 12.95 | 13.08 | 1.49 | 10.9 |
| 1 | EEC | 11.21 | 19.29 | 14.06 | 14.85 | 1.06 | 7.95 |
| 2 | TQW | 9.74 | 14.79 | 11.68 | 12.07 | 1.49 | 17.62 |
| 2 | EEC | 10.61 | 18.56 | 13.64 | 14.27 | 1.05 | 11.62 |
| 4 | TQW | 8.90 | 14.75 | 11.63 | 11.76 | 1.48 | 30.95 |
| 4 | EEC | 9.65 | 16.56 | 12.29 | 12.83 | 1.05 | 18.91 |
| 8 | TQW | - | - | - | - | - | OOM |
| 8 | EEC | 9.18 | 14.98 | 11.63 | 11.93 | 1.05 | 33.50 |
| 16 | TQW | - | - | - | - | - | OOM |
| 16 | EEC | 9.13 | 14.95 | 11.60 | 11.89 | 1.05 | 62.70 |

My reading:
- At equal window size TQW has the lower average perplexity in every pair except the 1-block row on 65B, where TQW's PTB is an outlier (17.61). On 7B TQW at 4 blocks (11.76, 30.95 GB) is the best row of Table H; EEC needs 16 blocks and 62.70 GB to reach 11.89. On 65B TQW at 2 blocks (8.66, 52.45 GB) beats EEC at 4 blocks (9.07, 47.71 GB).
- What EEC buys is time (about 1.4 to 1.6 times faster) and memory (about 1.4 to 1.8 times less) at equal window size, which makes larger windows feasible.
- Window size is a lever of the same order as the choice between EEC and TQW: 1 to 4 blocks moves EEC from 14.85 to 12.83 on 7B and from 10.95 to 9.07 on 65B. 8 to 16 blocks moves it by 0.04 for nearly double the memory.
- Training time is flat in window size.
- The 24 GB consumer-GPU remark for LLaMA-1-65B (p.9) holds only for the 1-block row (19.00 GB, WikiText2 8.31), not for the headline 4-block setting (47.71 GB, 6.87).

### Training without reassembly, Tables F and G (pp.18-19)

W4A4 LLaMA-1-7B, same training settings as QLLM.

| Method | Samples | Wiki2 | PTB | C4 | Avg. |
|---|---|---|---|---|---|
| EEC only | 128 | 16.64 | 38.58 | 28.33 | 27.85 |
| EEC only | 256 | 14.94 | 37.70 | 33.62 | 28.75 |
| EEC only | 512 | 12.35 | 29.39 | 31.59 | 24.44 |
| TQW without CR | 128 | 13.13 | 42.81 | 32.07 | 29.34 |
| TQW with CR | 128 | 8.90 | 14.75 | 11.63 | 11.76 |
| QLLM (CR + EEC) | 128 | 9.65 | 16.56 | 12.29 | 12.83 |

Table G prints no sample count; 128 follows from its use of QLLM's training settings (p.18).

My reading, with Table H's CR-only row (14.12 / 25.30 / 16.58): on 7B neither CR alone (14.12) nor EEC alone (16.64) beats OmniQuant's 11.26 on WikiText2; the combination does. Training without reassembly shows a calibration-overfit signature: low WikiText2 with very high PTB and C4 (TQW only: 13.13 / 42.81 / 32.07), and more WikiText2 samples for EEC-only improve WikiText2 while C4 gets worse than at 128 samples. Reassembly alone transfers better (C4 16.58).

EEC-only is far worse on 13B (189.35 WikiText2, Table 2) than on 7B (16.64, Table F). Not commented on.

### Merging the low-rank factors, Tables I, J, K (pp.19-20)

- Table I, largest MSE over all layers of 4-bit LLaMA-1-7B between channel-wise statistics before and after merging: P99 $5.42\times10^{-6}$, P999 $3.48\times10^{-6}$, max $7.11\times10^{-6}$, min $8.71\times10^{-6}$. The authors read this as merging not creating new outliers (p.19).
- Table J, MSE of weight merging: LLaMA-1-7B $4.04\times10^{-7}$, LLaMA-1-13B $3.64\times10^{-7}$. Its caption repeats Table I's caption.
- Table K, perplexity without and with weight merging (WM):

| Model | Method | Wiki2 | PTB | C4 | Avg. |
|---|---|---|---|---|---|
| 1-7B | without WM | 9.35 | 15.93 | 11.93 | 12.40 |
| 1-7B | with WM | 9.65 | 16.56 | 12.29 | 12.83 |
| 1-13B | without WM | 8.29 | 13.69 | 10.40 | 10.79 |
| 1-13B | with WM | 8.41 | 14.38 | 10.58 | 11.12 |

Merging costs 0.43 and 0.33 average perplexity (my arithmetic).

### Calibration set, Table O (p.21)

W4A4 LLaMA-1-7B perplexity. Rows are the calibration set, columns the evaluation set.

| Calibration | Wiki2 | PTB | C4 | Average |
|---|---|---|---|---|
| WikiText2 | 9.65 | 16.56 | 12.29 | 12.83 |
| PTB | 10.73 | 13.89 | 12.44 | 12.35 |
| C4 | 10.56 | 17.44 | 12.08 | 13.36 |

The authors call the effect minor (p.21). My reading: the best value in every column is the in-distribution one. The advantage is 0.91 to 1.08 on WikiText2, 2.67 to 3.55 on PTB (19 to 26%), 0.21 to 0.36 on C4. The headline WikiText2 numbers are calibrated on WikiText2.

### Number of calibration samples, Table P (p.21)

W4A4 LLaMA-1-7B, WikiText2 samples.

| Samples | Wiki2 | PTB | C4 | Average |
|---|---|---|---|---|
| 16 | 10.72 | 18.43 | 13.66 | 14.27 |
| 32 | 10.12 | 17.35 | 12.84 | 13.44 |
| 64 | 10.15 | 16.23 | 12.26 | 12.88 |
| 128 | 9.65 | 16.56 | 12.29 | 12.83 |
| 256 | 9.60 | 15.75 | 11.79 | 12.38 |

More samples help on average, but not monotonically per column: 64 is worse than 32 on WikiText2 and better than 128 on PTB and C4. 256 is best and is not the default.

### Not ablated

Grid size P, rank r, epochs, learning rate, the even/odd split for matching, per-site contribution (MSA vs up vs down projection), and W6A6 or W4A8 variants of any ablation.

## Limitations

### Stated by the authors
- Reassembly adds operations that split and merge channels at inference and so adds inference cost; kernel fusion with layer normalization or merging more channels than were split are suggested remedies (p.9).
- W6A6 has limited hardware support (p.8).
- Merging the low-rank factors into the weights adds quantization error (pp.6, 19).
- Larger reconstruction windows trade GPU memory for accuracy (p.19); more calibration samples cost compute and memory (p.21).

### Mine
- **No seeds, no variance.** One calibration draw per result. Table P has reversals between adjacent sample counts of 0.03 (WikiText2), 0.33 (PTB) and 0.03 (C4) perplexity, which gives a floor on run-to-run noise at W4A4 (no such table exists for W6A6). The W6A6 perplexity gaps to OmniQuant are 0.00 to 0.17, so they cannot be called significant from this paper alone.
- **In-distribution headline metric.** Calibration and the main perplexity metric are both WikiText2; the calibration split is not stated. Table O shows about 1 perplexity point of in-distribution benefit on WikiText2 for 7B. EEC trains for 10 epochs on those 128 sequences. Tables F, G and the 1-block TQW row of Table 4 show what overfitting to WikiText2 looks like in this setup.
- **Baseline provenance is mixed and partly unstated.** The paper says SQ and OS+ were reproduced, but OS+ perplexity is missing in most cells and no baseline hyperparameters are given. One-decimal rows (SQ, LLM-QAT, LLM-QAT+SQ accuracy on 1-7B W4A4) look carried over from earlier papers rather than re-run (my inference from the trailing zeros). See also the cross-note comparison below.
- **The 7.89-point headline is against the authors' own OS+ reproduction**, because OmniQuant was run in a restricted form on LLaMA-2-70B and collapsed (38.78). Appendix E attributes the figure to a different baseline: it says QLLM "outperforms SmoothQuant counterpart by an average of 7.89%" (p.16), but against SQ (48.64) the gap is 9.98; 7.89 is the gap to OS+ (50.73).
- **W6A6 is not a win on accuracy.** Behind OmniQuant on three of seven models, tied on one; CR alone is behind OS+ at W6A6 (Table E). The statement that QLLM consistently has lower perplexity than OmniQuant at W6A6 (p.8) has one tie.
- **W4A8 has no baseline** in Tables 1 and A.
- **The necessity of channel assembly is weakly supported.** Assembly costs accuracy (Table 2: 11.12 with adaptive CD+CA against 10.42 to 10.60 for CD-only at γ of 0.03 or more) and returns at most 0.7% throughput over CD-only (Table M). The appendix nevertheless reads Table M as demonstrating that assembly is necessary (p.20).
- **EEC is described as comparable to TQW** (p.9), but TQW is ahead in four of the five matched pairs, by 0.83 to 2.20 average perplexity; EEC is ahead by 0.22 only in the 1-block pair on 65B (Tables 4, H; my arithmetic).
- **Inference overhead is under-reported.** Only prefill-style throughput on one 2048-token segment for 7B and 13B; no decoding latency, no memory, no figure for the per-token dynamic min/max that per-token activation quantization requires, nothing for 30B to 70B. The paper does not say whether the QUIK kernels implement the quantizer used for the accuracy numbers. [FROM MEMORY] QUIK is itself a hybrid scheme that keeps some outlier columns at higher precision.
- **No reassembly site in LLaMA has a linear layer directly before it.** Normalization precedes the attention projections and the FFN up-projection, and a gated activation precedes the down-projection, so the Appendix B folding as stated applies at none of them and runtime layers are needed at all three. The one linear-to-linear pair, value projection into the attention output projection, is the site the paper excludes (p.8). This is my inference; the architecture facts are [FROM MEMORY], and the paper does not list which sites fold. It is consistent with every reassembled row of Table M paying a similar throughput cost.
- **Static indices.** Split counts and merge pairs come from calibration maxima and calibration similarity. An input whose outliers are larger or elsewhere is not protected, and the merge residual $\tfrac12(x_i-x_j)(W_{i:}-W_{j:})$ on new data is uncontrolled. No test of index stability across calibration draws or domains.
- **Still far from FP16 at W4A4** (9 to 11 accuracy points), and the Softmax output stays full precision, so W4A4 is not fully 4-bit.
- **Evaluation breadth.** Perplexity plus five multiple-choice tasks, LLaMA family only. The one generative test (Table B) is pairwise against OmniQuant with a GPT-4 judge and has no FP16 reference.
- **Internal inconsistencies.**
  - The text on p.9 introduces Table 4 as 4-bit LLaMA-7B; the caption says LLaMA-1-65B, and the 4-block EEC row (6.87 / 8.98) matches the 65B row of Table 1.
  - Table J's caption duplicates Table I's.
  - Algorithm 1 merges n pairs where n minus M are needed.
  - Eq. 6 uses an undefined $\hat V$.
  - Figure A's disassembly pseudo-code computes a scaling factor of one over the split count and then divides the input by it, which multiplies the channel by the split count instead of dividing as Eq. 3 requires. The assembly pseudo-code uses two undefined names (the expand width and the reduce mode), so mean versus sum is not specified there.
  - Table M's caption defines OOM, which the table does not use.

## Relation to other work in this project

- **SmoothQuant** (`SmoothQuant.md`): per-channel scale $s_j=\max|X_j|^{\alpha}/\max|W_j|^{1-\alpha}$ moves range from activation to weight within the same channel. QLLM's disassembly is, by my derivation above, the same activation-side move with an integer scale, with the weight-side factor realised as channel multiplicity instead of weight magnitude. QLLM adds a way to pay for outlier suppression in width rather than in weight range. Figure 1b is the paper's evidence that scaling leaves outliers.
- **OS+** (`OutlierSuppressionPlus-Corrected.md`): OS+ reduces its scale vector to one threshold $t$ with $s_j=\max(1,\max(X_{:,j}-z_j)/t)$, found by grid search on an attention-output MSE. QLLM's $T=\lceil\max|x|/\theta\rceil$ with Eq. 6 is the same construction with a ceiling and without the shift $z$; the paper says the adaptive search is motivated by OS+ (p.6). Per that note, OS+'s appendix cites QLLM as lifting the constraint that the scale must act on the same channel index in activation and weight.
- **OmniQuant** (`OmniQuant.md`): OmniQuant learns clipping (LWC) and an equivalent transformation (LET) per block by gradient descent, 20 epochs, on the same 128 x 2048 WikiText2 calibration. QLLM replaces the learned transformation with gradient-free reassembly, keeps plain MinMax, and replaces per-block training with low-rank training over 4-block windows. Cross-note checks:
  - QLLM's OmniQuant W4A4 perplexities for LLaMA-1 equal those in OmniQuant's own tables (11.26 / 14.51 and so on), consistent with being carried over.
  - For LLaMA-2 they differ: QLLM prints 14.61 / 18.39 (2-7B) and 12.28 / 14.64 (2-13B); the OmniQuant note records 14.26 / 18.02 and 12.30 / 14.55. QLLM does not explain the source.
  - QLLM's OS+ accuracy row for 1-7B W6A6 has the same five values the OmniQuant note records for OS+ in OmniQuant's Table 2 (with BoolQ removed), which suggests that row was carried over rather than reproduced (my inference).
  - QLLM's reproduced SmoothQuant perplexities are mostly weaker than the ones OmniQuant reports, for example W6A6 1-30B 5.37 against 4.55, W4A4 1-7B 52.85 against 25.25.
  - OmniQuant's own asymmetric-bit table records W4A8 LLaMA-1-7B WikiText2 5.87, below QLLM's 5.96 at W4A8, a comparison QLLM's tables omit.
- **LLM-QAT** (`LLM-QAT-verified.md`): QLLM leans on its MinMax-over-clipping result (p.3) and uses it as a W4A4 baseline on five tasks instead of LLM-QAT's own task set. That note also records that training on WikiText lowers WikiText2 perplexity while hurting C4 and zero-shot accuracy, which is the pattern in QLLM's Tables F and G.
- **Atom** (`Atom-verified.md`): copies QLLM's W4A4 numbers and reports much lower perplexity (LLaMA-1-7B 6.16 / 7.70 against 9.65 / 12.29), but with mixed precision for outlier channels and per-group dynamic activation quantization, so granularity differs. Atom's accuracy table places QLLM's five-task averages in a six-task column. That note groups QLLM with static activation quantization; the QLLM paper states per-token activation quantization (p.7).
- **DuQuant** (`DuQuant.md`): rotation plus permutation reaches 6.40 / 7.84 on LLaMA-1-7B W4A4 against QLLM's 9.65 / 12.29, with quantization in 50 s against 1.1 h on LLaMA-2-7B. The same note records QLLM using more prefill memory than SmoothQuant (5.349 against 4.782 GB) and running out of memory in a batch-64 decoding test, costs QLLM's own paper does not report. One discrepancy: DuQuant's W6A6 table lists QLLM at 5.91 for LLaMA-2-7B, which is QLLM's W4A8 value; QLLM's W6A6 value is 5.72 (Table A). I rely on the note here and did not reopen the DuQuant PDF.
- **GPTQv2** (`GPTQv2.md`): its W4A4 table carries OmniQuant 41.1 on LLaMA-2-70B, which matches QLLM's restricted OmniQuant* run (41.10), and QLLM at 11.8 / 9.09 / 7.00.
- **FP16 reference values**: QLLM prints 3.56 for LLaMA-1-65B WikiText2; other notes in this project record 3.53 (`AWQ.md` Table 4, `DuQuant.md`, `Atom-verified.md`).
- **QuaRot and other rotation methods** (`QuaRot.md`, `SpinQuant.md`, `DuQuant.md`): both families redistribute outlier magnitude across channels. Rotation does it exactly and at fixed width with a dense orthogonal mix; QLLM does it by duplicating individual channels (exact, wider) and then merging others (approximate). QLLM, first posted in October 2023 by its arXiv identifier, has no comparison with them.
- **Per-channel activation quantization**: the paper dismisses per-channel activation parameters as needing special kernels (p.4, citing Bondarenko et al. and RPTQ). My reading: disassembly emulates a per-channel step $T_i\alpha'$ with integer ratios using only standard per-token kernels plus duplication, so it is a width-for-granularity trade rather than a different principle.
- **Outlier channel splitting** (Zhao et al. 2019): cited once as value splitting (p.3), not discussed. [FROM MEMORY] OCS duplicates a channel and halves it to shrink outliers at the cost of width; disassembly is the T-way version applied to LLM activations, and assembly is what QLLM adds to recover the width. No note on OCS exists in this project.
- **QLoRA, INT2.1, ZeroQuant-V2**: the paper contrasts EEC with methods that keep extra full-precision low-rank weights at inference (pp.3-4); EEC merges them and pays the cost in Table K.

What this paper adds to the project: (1) evidence that a 1% width increase applied to the right channels removes most W4A4 damage without training (Table D); (2) a measured trade between multi-block window size, memory and accuracy for reconstruction-based PTQ (Tables 4, H); (3) a direct measurement of what merging a trained low-rank correction back into quantized weights costs (Table K).

## Open questions and research hooks

1. **Is assembly worth having?** Tables 2 and M say CD-only is more accurate and at most 0.7% slower than CD+CA. The paper blames CD's slowdown on widths that are not multiples of 32 or 64 (p.20). Test: CD-only with widths padded to such multiples, against CD+CA, on accuracy, throughput and memory.
2. **Multiplicity versus weight scaling at equal integer scale.** Run CD with multiplicity T against SmoothQuant-style scaling with s = T on the same channels and the same θ, and measure per-output-channel weight range inflation and layer output error. This isolates whether the gain is exactly the untouched weight range, as my derivation predicts. Hybrid: factor T into a multiplicity part and a scaling part and trace the width-accuracy frontier.
3. **Staggered copies.** Equal copies share one rounding error, so the outlier's effective step is $T\alpha'$. Split into unequal parts, or offset copies by fractions of a step with zero sum, so that their errors partly cancel. Test whether layer output error drops at fixed γ.
4. **Threshold rule.** My idealised analysis puts the best θ at the top of the ordinary range. Compare the searched θ per layer with a robust estimate of that range (for example a high percentile of the per-channel maxima). If they agree, the grid search and the unknown P can be replaced by a closed-form rule.
5. **Grid design.** Linear grid between min and max of the channel maxima; try a log grid and report sensitivity to P.
6. **Better merging.** Eq. 4 fixes the merged activation to the mean and the weight to the sum, which is exact only for equal activations or equal rows. Channels that are proportional ($x_j\approx c\,x_i$) could be merged exactly with weight $W_{i:}+c\,W_{j:}$. Test a scale-aware distance and least-squares merge weights; also replace the even/odd bipartition with a min-cost matching, since only γM merges are needed.
7. **Index stability.** Jaccard overlap of split channels and merge pairs across calibration seeds and across WikiText2, PTB, C4 calibration; relate to the cross-domain gaps in Table O.
8. **Merge-aware EEC.** Train through $\mathrm{quant}(W+AB)$ with a straight-through estimator instead of the unquantized $AB$ path, so that the stored model is the trained one; target is closing the Table K gap (12.40 to 12.83 on 7B).
9. **EEC against TQW at matched memory and at higher rank.** Table H has TQW at 4 blocks ahead of EEC at 8 blocks with similar memory. Sweep rank and window jointly.
10. **Is window size a general lever?** Going from 1 to 4 blocks is worth about 2 average perplexity points here. Test the same windows with OmniQuant-style training and with GPTQ-style layer-wise compensation after reassembly, to see whether cross-block compensation needs gradients.
11. **Overfitting control.** Held-out block reconstruction loss per epoch for EEC and TQW; all-model versions of Table O including zero-shot accuracy, not only perplexity on 7B.
12. **Why W6A6 accuracy regresses on large models.** Check whether the search returns the identity at W6A6 on 30B, 65B and 70B; if not, the bit-width-independent merging error may dominate once quantization noise is small.
13. **Reassembly on top of rotation.** After a Hadamard or learned rotation, are there residual outlier channels, in particular at deep down-projection inputs (Figures B-D), where a small amount of disassembly still helps?
14. **Static activation quantization.** All results use per-token dynamic ranges. Under static per-tensor activation ranges, channel outliers cost more; reassembly may matter more there, and token-level outliers, which reassembly does not address, may dominate.
15. **Variance.** Five calibration seeds for the main W4A4 and W6A6 rows.

## Reproducibility

- **Given**: calibration 128 x 2048 tokens from WikiText2; rank 4; 10 epochs; batch size 1; 4-block windows; AdamW with linear LR decay; lr 5e-4, 1e-4 for LLaMA-2-70B; one A100-80G; LM Evaluation Harness; per-channel weights, per-token activations, MinMax; Softmax output in full precision; reassembly before all projections except the attention output projection (pp.7-8).
- **Not given**: grid size P; how a fixed γ maps to θ; the FFN reassembly objective; whether the search uses quantized or full-precision inputs from earlier layers; the EEC loss, initialisation, weight decay and gradient estimator; whether windows overlap; calibration split; seeds; perplexity evaluation sequence length; harness version; SmoothQuant and OS+ baseline settings; source of the OmniQuant and LLM-QAT numbers; whether embeddings and the output head are quantized; KV-cache handling.
- **Code**: two repositories named in the abstract (p.1), URLs not printed. Runtime pseudo-code for the split and merge layers is in Figure A (p.16), with the defects noted under Limitations.
- **Runtime**: Table N (1.05 / 1.79 / 9.05 GPU hours for LLaMA-2-7B / 13B / 70B); Tables 4 and H for EEC and TQW time and memory by window size; Tables 3 and M for throughput. DuQuant's independent timing of QLLM on LLaMA-2 (1.1 / 1.7 / 9.3 h, per `DuQuant.md`) agrees with Table N.
- **Internal consistency**: the default-configuration numbers agree across Tables 1, 2, 4, F, G, H, K, O and P.
