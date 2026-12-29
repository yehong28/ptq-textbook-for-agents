# GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of LLM

- **Title check (p.1)**: the title printed on page 1 is "GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of LLM". It matches the assigned paper and the filename.
- **PDF**: `ptq/inbox/pdf/GEAR.pdf` (28 pages)
- **Authors (p.1)**: Hao Kang*, Qingru Zhang*, Souvik Kundu, Geonhwa Jeong, Zaoxing Liu, Tushar Krishna, Tuo Zhao (* equal contributions)
- **Affiliations (p.1 footnote)**: Georgia Tech (Kang, Zhang, Jeong, Krishna, Zhao); Intel (Kundu); University of Maryland (Liu)
- **Venue or status (p.1)**: no venue is printed. The title block carries only the date October 2, 2024, so this version is a preprint. [FROM MEMORY] I believe a version was presented at the ENLSP workshop at NeurIPS 2024; not stated in the PDF and not verified.
- **arXiv stamp (p.1 margin)**: arXiv:2403.05527v4 [cs.LG], 30 Sep 2024
- **Code (p.1, abstract)**: https://github.com/HaoKang-Timmy/GEAR
- **Scope**: KV-cache (stored activation) compression only. Weights and every other tensor stay FP16 in the accuracy experiments (p.9). No calibration data, no weight PTQ. Its use for a weight-PTQ project: (a) a quantized + low-rank + sparse decomposition fitted online to an activation tensor, (b) 2-bit against 4-bit KV behaviour under long chain-of-thought generation, (c) a worked case of how overhead accounting changes what "2-bit" means.
- **Tags**: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic, visual read or criticism. Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs. Paper text is paraphrased; numbers, equations and identifiers are as printed.

## Read coverage

- 28 pages. Read in full: pp.1-16 (abstract, Sections 1-6, Tables 1-2, Figures 1-4) and pp.20-28 (appendix Sections 7-15: Algorithms 1-2, Tables 3-10, Figures 5-7). Skimmed: the reference list, pp.16-20.
- The appendix is not lettered. It continues the main numbering as Sections 7 to 15. Section 7 has a heading and no body (Algorithm 1 floats to p.21). Section 9 (pp.20-22) repeats Section 5 (pp.14-15) word for word.
- Read both ways: the page-marked text `ptq/inbox/text/GEAR.txt`, and all ten rendered chunks under `ptq/inbox/text/2403.05527/` (p001-003 through p028-028). Equations (1)-(6), both algorithm boxes, Tables 1-10 and Figures 1-7 were seen as typeset. The figures are raster images inside the PDF; I also extracted the 16 figure images from `GEAR.pdf` and viewed them at higher resolution to confirm every printed label.
- The text layer scrambles all six equations and detaches the row labels of Table 6; it contains no figure content. Everything quoted from those items comes from the render.
- Not recoverable: values that are plotted but not printed. That is all of Figures 1a, 1b, 2a, 2b, 2c, 4a, 4b, 4c, and the individual points of Figures 3b, 3c, 5a, 5b (only the legend maxima are printed; Table 6 gives the V100 points). Printed labels I do use: bar labels in Figures 1c and 3a, legend maxima in Figures 3b, 3c, 5a, 5b, and the pie percentages in Figure 6. Statements about how a plot looks are marked as visual reads and carry no numbers.
- Transcription check [mine]: I recomputed the "All Ave." column of Table 1, the "Ave. KV" column of Table 9 and the throughput column of Table 6 (batch size × 500 / time) from the transcribed cells. Tables 6 and 9 agree to within rounding. Two Table 1 averages and one average quoted in the text do not; they are listed under Limitations.

## Core problem

The KV cache grows with model size, batch size and sequence length and becomes the memory bottleneck of generative inference. The paper's example: a 30-billion-parameter model, input length 1024, batch 128, up to 180 GB of KV cache (p.2, citing the H2O paper). Offloading the cache to CPU memory or NVMe is limited by PCIe bandwidth (p.2).

Two families of compressors exist: token dropping (H2O and others) and group-wise quantization (FlexGen per token; KIVI and KVQuant per channel for keys and per token for values) (pp.2-3). The paper's claim is that both are close to lossless on short-answer tasks but break on long, reasoning-heavy generation at high compression, meaning 4-bit or 2-bit quantization or more than 50% of tokens dropped (p.3). Its diagnosis: the approximation error between the original and the compressed cache is too large, and autoregressive decoding compounds it step by step (p.3, Figure 1).

The fix (pp.3-4, 6-8): keep an existing quantizer as a backbone and add two cheap correction terms, so that each key or value matrix is stored as

$$X \approx \hat D + L + S,$$

with $\hat D$ the quantized backbone, $L$ a head-wise low-rank approximation of the quantization residual, and $S$ a sparse matrix holding a small fraction of outlier entries in full precision. It is computed in one pass, with no iteration and no calibration. GEAR-L is the variant without $S$ (p.4, p.8). A streaming buffer keeps the newest $n_b$ tokens in full precision and compresses them in blocks (p.4, p.8).

Headline claims (abstract p.1; p.4; p.15): accuracy close to FP16 at 2 bits, up to 24.42% better than the best baseline and 14.95% better on average; peak memory lower by up to 2.39×; throughput higher by 2.1× to 5.07×.

Where those numbers come from [mine]:
- 24.42 = 54.59 − 30.17, GEAR against KIVI at 2 bits on LLaMA3-8B GSM8k-CoT (Table 1). Absolute accuracy points.
- 14.95 = 40.20 − 25.25, the "All Ave." of GEAR against KIVI at 2 bits over three models and three tasks (Table 1). Absolute points.
- 5.07 = 63.38 / 12.5, GEAR-L at batch 18 against FP16 at batch 3 on a 16 GB V100 (Table 6). This is GEAR-L, not GEAR; GEAR reaches 55.21 token/s, 4.42×.
- 2.39× compares FP16 at batch 18, measured on a different, larger GPU, with a compressed run at batch 18 on the V100 (pp.22-23). The FP16 figure is not printed.
- 2.1× is from the RTX Titan run (p.23). The legend maxima in Figure 5b give 232.74 / 113.29 = 2.05 for GEAR.

## Mathematics

The paper has six numbered equations and no theorem, lemma or bound.

### Background (Eq. 1-2, pp.4-5)

Multi-head attention with $L$ layers, $H$ heads, input $X\in\mathbb R^{n\times d}$ (Eq. 1, p.4):

$$\mathrm{MHA}(X)=\mathrm{Concat}\big(H^{(1)},\dots,H^{(H)}\big)W_o,\qquad H^{(i)}=\mathrm{Softmax}\!\Big(Q^{(i)}K^{(i)\top}/\sqrt{d_H}\Big)V^{(i)},$$

with $Q^{(i)}=XW_{q_i}$, $K^{(i)}=XW_{k_i}$, $V^{(i)}=XW_{v_i}$, $W_{q_i},W_{k_i},W_{v_i}\in\mathbb R^{d\times d_H}$, and $d_H$ typically $d/H$.

Prefill and decoding (pp.4-5). Prefill of $X_0\in\mathbb R^{n\times d}$ gives $K_0=\mathrm{Concat}(K^{(1)},\dots,K^{(H)})$ and $V_0=\mathrm{Concat}(V^{(1)},\dots,V^{(H)})$, both in $\mathbb R^{n\times d}$ (heads concatenated for notation; the footnote is printed on p.6). At decode step $t$, $1\le t\le n_g$: $K_t=K_{t-1}\Vert k_t$, $V_t=V_{t-1}\Vert v_t$, and attention is computed between $q_t$ and $K_t,V_t$ only.

Group-wise quantizer (Eq. 2, p.5), bit-width $b$, group size $g$, group $i$ with index set $\mathcal G_i=\{(t_i,c_i),\dots,(t_i,c_i+g)\}$:

$$\mathrm{Quant}^{(\text{per-token})}_{b,g}(X)_{\mathcal G_i}=\Big\lceil \big(X_{\mathcal G_i}-\min X_{\mathcal G_i}\big)/\Delta_i\Big\rfloor,\qquad \Delta_i=\big(\max X_{\mathcal G_i}-\min X_{\mathcal G_i}\big)/(2^b-1).$$

$\Delta_i$ is the scale and $\min X_{\mathcal G_i}$ the zero-point, both stored in full precision per group. [mine] The printed index set has $g+1$ elements; it should end at $c_i+g-1$.

KCVT (p.5) is the paper's name for the coarse version of the KIVI layout: every key channel is one group of size $n$ (all tokens), every value token is one group of size $d$ (all channels). The motivation is overhead: small groups mean many full-precision scales and zero-points, and per-channel groups force a full-precision residual window whose length is a multiple of the group size (p.5).

### Objective (Eq. 3, p.6)

For $X\in\{K_t,V_t\}$:

$$\min_{\hat D,\,L,\,S}\ \big\lVert X-\hat D-L-S\big\rVert_F .$$

The constraints are not written. [mine] As printed the minimum is zero (take $S=X$). The intended feasible set is: $\hat D$ representable with $b$ bits under the chosen grouping, $\mathrm{rank}(L_h)\le r$ for each head block, and $S$ with at most $s\%$ non-zeros per channel or token.

The paper notes that one could alternate quantization, SVD and outlier extraction until convergence, as LoftQ does for weights, and rejects that because of latency (pp.6-7). It uses one pass.

### Outlier-aware quantization (Eq. 4-5, p.7)

Per-vector filter, aligned with the per-channel key / per-token value grouping:

$$\mathrm{Filter}_s(X)_{ij}=\begin{cases}X_{ij} & \text{if } X=K_t \text{ and } X_{ij} \text{ is in the top or bottom } \tfrac{s}{2}\% \text{ of channel } X_{\cdot j},\\ X_{ij} & \text{if } X=V_t \text{ and } X_{ij} \text{ is in the top or bottom } \tfrac{s}{2}\% \text{ of token } X_{i\cdot},\\ 0 & \text{otherwise,}\end{cases}$$

$$S=\mathrm{Filter}_s(X),\qquad \hat D=\mathrm{Quant}^{(\text{Selected scheme})}_b(X-S).$$

$S$ is stored in full precision as two index vectors and one value vector (p.7). The paper's own caveat: outliers alone do not reach 2 bits on hard tasks, and a large $S$ is expensive (p.7).

### Head-wise low-rank residual (Eq. 6, pp.7-8)

Residual $R=X-(\hat D+S)\in\mathbb R^{n\times d}$, split by head: $R_h=R[:,(h-1)d_H:hd_H]\in\mathbb R^{n\times d_H}$, $1\le h\le H$, with SVD $R_h=\sum_{i=1}^{k}\sigma_iu_im_i^\top$, $\sigma_1\ge\dots\ge\sigma_k$. Then

$$L_h=A_hB_h^\top=\mathrm{SVDSolver}_r(R_h),\qquad A_h\in\mathbb R^{n\times r},\ B_h\in\mathbb R^{d_H\times r},\qquad L=\mathrm{Concat}(L_1,\dots,L_H).$$

The empirical premise is that the spectrum of $R_h$ drops fast at the start (Figure 2b), read as a coherent component shared across tokens (pp.7-8). The paper's sizing example: $n=1024$, $d_H=128$, $r=4$ (p.8). SVDSolver is a power iteration taken from PowerSGD (Algorithm 2, p.22). With a batch, the decomposition is done per batch element and per head (p.8).

### Steps the paper does not write out [mine]

Everything in this subsection is my own derivation.

**1. Dequantization and step size.** Eq. 2 gives only the integer code. The reconstruction is $\tilde X_{\mathcal G_i}=\Delta_i\,\hat X_{\mathcal G_i}+\min X_{\mathcal G_i}$, with per-entry error at most $\Delta_i/2$ and, if rounding error is uniform within a step, mean squared error $\Delta_i^2/12$. At $b=2$ the step is range/3, at $b=4$ range/15, so the 2-bit error energy is 25 times the 4-bit one for the same range. Removing the $s/2\%$ tails shrinks the range and hence $\Delta_i$; that is the whole effect of $S$ on the non-outlier entries.

**2. The one pass is a single block-coordinate sweep of Eq. 3.** $S$ is fixed by a rule, $\hat D$ is chosen given $S$, $L$ given both. For fixed $\hat D,S$ the Frobenius norm separates over head blocks, so by Eckart-Young the best head-wise rank-$r$ term leaves

$$\big\lVert X-\hat D-L-S\big\rVert_F^2=\sum_{h=1}^{H}\ \sum_{i>r}\sigma_i(R_h)^2 .$$

The fraction of quantization error removed in head $h$ is $\sum_{i\le r}\sigma_i^2/\sum_i\sigma_i^2$. The paper never reports this fraction. The sweep is not a joint minimiser: $\hat D$ is not re-fitted to $X-L-S$ once $L$ is known.

**3. What Algorithm 2 returns.** Iterations before the last compute $B\leftarrow X^\top XB$ with no normalisation. The last iteration orthonormalises $B$, sets $A=\mathrm{qr}(XB)=:Q$ and $B=X^\top Q$. So the output is $AB^\top=QQ^\top X$, the orthogonal projection of $X$ onto an $r$-dimensional column subspace, with $\mathrm{range}(Q)=\mathrm{range}\big(X(X^\top X)^{L-1}B_0\big)$. Consequences:
- $\lVert X-QQ^\top X\rVert_F^2=\lVert X\rVert_F^2-\lVert Q^\top X\rVert_F^2\ \ge\ \sum_{i>r}\sigma_i^2$, with equality only when $Q$ spans a top-$r$ left singular subspace. For any $Q$ the error is at most $\lVert X\rVert_F$, so the low-rank term cannot increase the Frobenius error even after one iteration from a random start.
- Standard subspace iteration: the part of $\mathrm{range}(Q)$ outside the top-$r$ subspace shrinks by about $(\sigma_{r+1}/\sigma_r)^2$ per iteration, so convergence is slow when the spectrum is flat after index $r$.
- With no normalisation between iterations the columns of $B$ align with the leading singular vector and grow like $\sigma_1^{2l}$; in FP16 this limits how many iterations are usable. The iteration count is not given anywhere in the paper.
- Cost per call: two products of size $n\times d_H$ by $r$ per iteration, $O(L_{\text{iter}}\,n\,d_H\,r)$ per head and $O(L_{\text{iter}}\,n\,d\,r)$ per key or value matrix, plus $O((n+d_H)r^2)$ for the two QR steps.

**4. A null model for Figure 2b.** If the entries of $R_h$ were i.i.d. with variance $\sigma^2$, then $\lVert R_h\rVert_F^2\approx\sigma^2nd_H$ and no singular value exceeds about $\sigma(\sqrt n+\sqrt{d_H})$ (Marchenko-Pastur edge). The top-$r$ share of the energy is then at most $r\,(1/\sqrt{d_H}+1/\sqrt n)^2$, which is 5.7% for $r=4$, $n=1024$, $d_H=128$; a flat spectrum gives $r/\min(n,d_H)=3.1\%$. A rank-4 term can therefore matter only if the quantization residual is far from white noise. Figure 2b is the paper's evidence that it is. One plausible source of structure: the residual is a deterministic function of $X$, and at 2 bits a channel whose values sit inside one quantization cell has a non-zero mean error over tokens. That token-constant part, $\mathbf 1\mu_h^\top$ with $\mu_h$ the per-channel mean of $R_h$, has rank one. Part of what $L_h$ removes may simply be the quantizer's per-channel bias. The paper does not test this.

**5. Attention with the decomposed cache.** For head $h$ and a new query $q_h\in\mathbb R^{d_H}$:

$$K_hq_h\approx\hat D^K_hq_h+A^K_h\big(B^{K\top}_hq_h\big)+S^K_hq_h,\qquad a^\top V_h\approx a^\top\hat D^V_h+\big(a^\top A^V_h\big)B^{V\top}_h+a^\top S^V_h .$$

The low-rank terms cost $O(r(n+d_H))$ per head and step instead of $O(nd_H)$. This is the paper's separate-path trick, which it states only as down projection $q_h^\top B_h$ followed by up projection $(q_h^\top B_h)A_h^\top$ (p.9).

**6. Storage.** See the accounting table in the Algorithm section.

## Algorithm

### Algorithm 1, GEAR (p.21), as printed

```
input: {K_0, V_0} of each layer, sparsity ratio s, bit-width b,
       rank r_p for prefill tokens, rank r_g for generated tokens, buffer B

prefill phase:
  for X in {K_0, V_0}:
      S     = Filter_s(X)
      D_hat = Quant_b(X - S)
      R     = X - D_hat - S
      for h = 1..H:  L_h = SVDSolver_{r_p}(R_h)
      L     = Concat(L_1, ..., L_H)
      replace X with D_hat + L + S

decoding phase:
  for t = 1..n_g:
      if t mod n_b == 0:
          for X in {K_B, V_B}:
              S     = Filter_s(X)
              D_hat = Quant_b(X - S)
              for h = 1..H:  L_h = SVDSolver_{r_g}(X - D_hat - S)
              L     = Concat(L_1, ..., L_H)
              replace X with D_hat + L + S
          K_t = K_{t-n_b} || K_B ;  V_t = V_{t-n_b} || V_B
      else:
          generate token x_t ; push k_t to K_B and v_t to V_B
```

Notes on the box [mine]:
- Printed line 20 (decode phase) passes the whole residual to the solver inside the head loop; printed line 8 (prefill phase) passes $R_h$. Line 20 should read $R_h$.
- A token is generated only in the else branch, so as written no token is produced on steps where $t \bmod n_b=0$, and the buffer is never emptied. Both are slips in the pseudocode.
- The input is the already computed prefill cache. So the prompt's own forward pass runs on exact keys and values and compression affects decoding only, as in KIVI (KIVI note). The paper does not say this in words.
- "Replace X with $\hat D+L+S$" describes the value the model sees. The three parts are stored separately (Section 11.3, p.25).
- For keys the filter works per channel over the tokens in hand. In the decode phase that is $n_b$ tokens, and $\tfrac s2\%$ of 20 or 64 entries is less than one entry. The paper does not say how this is rounded.
- Eq. 5 quantizes $X-S$, in which outlier positions hold 0. Whether those zeros are excluded from the group minimum and maximum is not stated; if they are not, a zero outside the remaining range widens it.

### Algorithm 2, power iteration (p.22), as printed

```
require: X in R^{n x d}, loop iterations L, "low rank fraction" r
output:  A in R^{n x r}, B in R^{d x r}, A B^T = L
random_initialize(A); random_initialize(B)
while l < L:
    if l == L-1:  B <- QRdecomposition(B)
    A = X B
    if l == L-1:  A <- QRdecomposition(A)
    B = X^T A
    l <- l + 1
```

[mine] $l$ is never initialised, the random $A$ is overwritten before it is read, and $L$ is used for three things in the paper (layer count, low-rank matrix, iteration count). $r$ is called a fraction here and a rank everywhere else.

### Streaming buffer and kernels (pp.8-9)

- New tokens' keys and values go to a full-precision buffer of size $n_b$; every $n_b$ steps the buffer is compressed and its low-rank term is computed on the new tokens only (p.8). With KCVT the buffer size is free and the paper picks a small one, with $n_b=20$ given as the example (pp.4, 8). With KIVI the buffer has to be a multiple of the group size (p.8).
- Dequantization is fused with the matrix product in CUDA; the low-rank path is computed separately (p.9).

### Cost

- **Calibration**: none. The method is applied at inference time to the live cache (p.10).
- **Complexity**: the paper gives no asymptotic cost. My estimate is item 3 above.
- **Time, as measured** (Figure 3a, p.12; LLaMA2-7B, V100, batch 18, average of three trials): share of wall-clock time for GEAR-L is Others 91, Quant 6, Low Rank 3; for GEAR it is Others 80, Quant 7, Low Rank 4, Sparsity 9. "Others" is mostly the model forward pass (p.13). Absolute times are in Table 6 below.
- **Memory**: reported as "KV size", the compressed size as a percentage of the FP16 size, i.e. the inverse of the compression ratio (footnote p.3; Table 2 caption). The formula is not given. Components (Section 11.3, p.25): quantized integers, scale and zero-point ("SZ FP16"), the full-precision buffer, the sparse part and the low-rank part.

Storage accounting [mine]. Back-solved = Figure 6 pie share × the Table 9 KV size of the same configuration (Mistral-7B, GSM8k-CoT: 28.5, 24.5, 31.3, 29.3%). Predictions assume FP16 scales, values and factors and $c$ index bits per outlier; $n$ is the prefill length (900 for GSM8k-CoT, Table 3) and $d_H=128$ as in the paper's own example (p.8).

| Component | Fraction of the FP16 cache | Predicted | Back-solved from Figure 6 and Table 9 |
|---|---|---|---|
| $b$-bit integers | $b/16$ | 12.5 (2-bit), 25.0 (4-bit) | 12.48, 12.49 (KIVI backbone); 23.66, 25.20 (KCVT backbone) |
| Scale and zero-point, group size $g$ | $2/g$ | 3.125 at $g=64$ | 3.13, 3.11 (KIVI); 0.03, 0.06 (KCVT) |
| Full-precision buffer | $n_b/n$ | 7.11 at $n_b=64$; 2.22 at $n_b=20$ | 7.10, 7.11 (KIVI); 2.10, 2.23 (KCVT) |
| Low-rank factors | $r\,(1/d_H+1/n)$ | 3.57 at $r=4$; 1.79 at $r=2$ | 1.80, 1.79, 1.69, 1.79 |
| Sparse part, $s=2\%$ | $\tfrac{s}{100}\cdot\tfrac{16+c}{16}$ | 2.0 at $c=0$; 4.0 at $c=16$ | 3.99 (KIVI); 3.79 (KCVT) |

What this shows:
- $b/16+2/g+n_b/n$ with $g=64$, $n_b=64$ reproduces all six KIVI and per-token cells of Table 9 after rounding: 22.7 / 20.5 / 21.9 at 2 bits and 35.2 / 33.0 / 34.4 at 4 bits for prefill lengths 900 / 1304 / 1021. This suggests the buffer is charged on top of a fully quantized prefill cache and that generated tokens are not in the denominator.
- The KCVT cells (27.5 / 26.7 / 27.2 for LLaMA2-13B and Mistral-7B) fit $n_b=20$ to within 0.3 point, and the buffer share in the KCVT pies (2.10 and 2.23 points) is close to 20/900. The paper never restates the KCVT buffer size in the experiments section; this is the only confirmation.
- The low-rank share equals the cost of rank-2 FP16 factors, or of rank-4 factors at 8 bits. Rank 4 is what the text gives for the prefill (pp.9-10); with FP16 factors it would cost about twice the printed share. The precision at which $A_h$ and $B_h$ are stored is not stated. In the 2-bit rows of Table 9 the step from KIVI to GEAR-L is 1.7 to 1.8 points on LLaMA2-13B and Mistral-7B but 2.2 to 2.3 on LLaMA3-8B, also unexplained.
- Table 9 charges the sparse part +4.0 points with the KIVI backbone (GEAR minus GEAR-L, every cell), which is 32 bits per outlier, and +2.0 points with the KCVT backbone, which is 16 bits. Table 8 charges 3.0 points (outlier-aware KIVI 24.5% against KIVI 21.5%), which is 24 bits. Three prices for the same $s=2\%$. The KCVT pie of Figure 6 implies 3.79 points, not 2.0.
- In the KCVT pies the integer part is 23.66 points for GEAR and 25.20 for GEAR-L. Removing 2% of the entries cannot explain a 6% drop.
- The streaming scheme stores a new $B_h$ per head for every $n_b$ tokens. If the factors are FP16, decode tokens cost $r(1/d_H+1/n_b)$: 11.6% of FP16 at $r=2$, $n_b=20$, and 4.7% at $n_b=64$. The reported sizes do not show this because generated tokens are a small share of the sequence and are outside the denominator.

## Experimental setup

- **Models** (pp.9-12): LLaMA3-8B, LLaMA2-13B and Mistral-7B for the CoT tasks; LLaMA2-7B and LLaMA3-8B for GSM8k 5-shot; LLaMA2-7B for LongBench, the efficiency runs and the H2O comparison. Hugging Face checkpoints run in the authors' own PyTorch inference framework (p.9). Checkpoint variants (base, chat or instruct; Mistral version) are not named.
- **What is quantized**: the KV cache only, at 4 bits and 2 bits. All other tensors are FP16 (p.9). Exception: the efficiency runs load the weights in 8 bits with bitsandbytes to fit larger batches (p.13, p.26). No accuracy is reported under 8-bit weights.
- **Granularity**: uniform asymmetric min-max (Eq. 2). 4-bit backbone: KCVT. 2-bit backbone: KIVI with group size 64 and residual length 64, because KCVT degrades badly at 2 bits (p.10). The superscript on each GEAR row names the backbone.
- **GEAR hyperparameters** (pp.9-10): $s=2\%$; $r=4$ for prefill tokens; $r=2$ for each block of $n_b$ decoded tokens; $n_b=64$ with KIVI. For KCVT, $n_b=20$ is given only as an example (pp.4, 8).
- **Calibration data**: none.
- **Baselines** (p.10): per-token group-wise quantization as in FlexGen, $g=64$; KCVT; KIVI with $g=64$, $n_b=64$ (Table 1) and with $g=32$, $n_b=128$ in the 2-bit row of Table 2; H2O at 50% of tokens (Table 10); outlier-aware KIVI (Table 8). KVQuant is left out because it needs calibration (p.10). All baseline numbers are the authors' own runs except the three cells marked † in Table 2, which are taken from other papers (caption, p.11).
- **Tasks**: GSM8k, AQuA and BBH with the chain-of-thought prompts of Fu et al. (2023), called 8-shot in the text (p.10); LongBench, 21 tasks, scored with its own metrics (p.12); GSM8k with standard 5-shot prompts following KIVI (p.12).
- **Hardware**: one NVIDIA V100 16 GB for the main efficiency study (p.12); an RTX Titan 24 GB for the second (p.23); an unnamed larger GPU for the FP16 run at batch 18 (p.23). Hardware for the accuracy runs is not stated.
- **Not stated**: decoding strategy and temperature, seeds, number of accuracy runs, answer-extraction rules, the LongBench truncation length, the power-iteration count.

**Table 3 (p.23), statistics of the reasoning tasks.**

| Task | # evaluation examples | Prefill length | Generation length |
|---|---|---|---|
| GSM8k with 8-shot CoT | 1319 | 900 | 256 |
| AQuA with 8-shot CoT | 254 | 1304 | 196 |
| BBH with 3-shot CoT | 6511 | 1021 | 196 |
| GSM8k with 5-shot examples | 1319 | 672 | 96 |

**Table 4 (p.23).** LongBench (average): 4750 evaluation examples, prefill length 3642, generation length 256.

**Table 5 (p.24), LongBench datasets, copied from Bai et al. (2023).** Average length / metric / number of examples. Single-document QA: NarrativeQA 18,409 / F1 / 200; Qasper 3,619 / F1 / 200; MultiFieldQA-en 4,559 / F1 / 150; MultiFieldQA-zh 6,701 / F1 / 200. Multi-document QA: HotpotQA 9,151 / F1 / 200; 2WikiMultihopQA 4,887 / F1 / 200; MuSiQue 11,214 / F1 / 200; DuReader 15,768 / Rouge-L / 200. Summarization: GovReport 8,734 / Rouge-L / 200; QMSum 10,614 / Rouge-L / 200; MultiNews 2,113 / Rouge-L / 200; VCSUM 15,380 / Rouge-L / 200. Few-shot: TREC 5,177 / Accuracy (CLS) / 200; TriviaQA 8,209 / F1 / 200; SAMSum 6,258 / Rouge-L / 200; LSHT 22,337 / Accuracy (CLS) / 200. Synthetic: PassageCount 11,141 / Accuracy (EM) / 200; PassageRetrieval-en 9,289 / Accuracy (EM) / 200; PassageRetrieval-zh 6,745 / Accuracy (EM) / 200. Code: LCC 1,235 / Edit Sim / 500; RepoBench-P 4,206 / Edit Sim / 500. [mine] The example counts sum to 4750, matching Table 4. The average prefill length of 3642 is far below these averages, so inputs were truncated; the rule is not given.

## Results

Bold marks the cells the paper prints in bold. Column prefixes: L3-8B = LLaMA3-8B, L2-13B = LLaMA2-13B, Mistral = Mistral-7B.

**Table 1 (p.9), chain-of-thought reasoning, accuracy. "Ave. KV size" is the average remaining size against FP16. N.A. = extremely degenerate.**

| Method | Bit | Ave. KV size | L3-8B GSM8k | L3-8B AQuA | L3-8B BBH | L2-13B GSM8k | L2-13B AQuA | L2-13B BBH | Mistral GSM8k | Mistral AQuA | Mistral BBH | All Ave. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 100% | 54.21 | 38.19 | 53.66 | 30.34 | 21.65 | 40.79 | 42.84 | 35.04 | 47.92 | 40.52 |
| Per-token Q., g=64 | 4 | 34.2% | 37.07 | 39.37 | 46.42 | 20.85 | 18.90 | 34.72 | 31.47 | 29.13 | 28.88 | 31.94 |
| KCVT Quant | 4 | 27.1% | 45.59 | 36.61 | 51.67 | 21.14 | 21.05 | 36.71 | 30.31 | 24.37 | 46.86 | 34.92 |
| KIVI, g=64, n_b=64 | 4 | 34.2% | 46.25 | 36.22 | 48.03 | 22.14 | 21.65 | 37.76 | 32.83 | 25.98 | 44.56 | 35.05 |
| GEAR-L (KCVT), r=4 | 4 | 29.0% | 53.44 | 38.98 | 52.23 | **30.25** | 23.23 | 38.52 | **43.06** | 33.07 | 47.42 | 40.02 |
| GEAR (KCVT), s=2%, r=4 | 4 | 31.0% | **54.76** | **40.55** | **52.74** | 30.17 | **24.05** | **40.63** | 41.93 | **34.57** | **47.84** | **40.80** |
| Per-token Q., g=64 | 2 | 21.7% | 3.56 | 9.84 | 4.72 | N.A. | 10.54 | N.A. | N.A. | 11.42 | 5.93 | 7.67 |
| KIVI, g=64, n_b=64 | 2 | 21.7% | 30.17 | 25.36 | 30.92 | 16.60 | 17.72 | 29.43 | 23.35 | 22.44 | 31.28 | 25.25 |
| GEAR-L (KIVI), r=4 | 2 | 23.6% | 52.62 | 38.19 | **51.44** | 26.61 | 20.87 | 39.44 | 39.27 | 29.92 | 46.36 | 38.34 |
| GEAR (KIVI, g=64), s=2%, r=4 | 2 | 27.6% | **54.59** | **38.19** | 50.30 | **30.27** | **23.62** | **39.67** | **43.14** | **33.96** | **48.03** | **40.20** |

Derived from Table 1 [mine]:
- Per-model means, FP16 / KIVI-2 / GEAR-L-2 / GEAR-2: LLaMA3-8B 48.69 / 28.82 / 47.42 / 47.69; LLaMA2-13B 30.93 / 21.25 / 28.97 / 31.19; Mistral-7B 41.93 / 25.69 / 38.52 / 41.71.
- Gap to FP16 per cell. GEAR at 2 bits: from −3.36 (LLaMA3-8B BBH) to +1.97. GEAR-L at 2 bits: from −5.12 (Mistral AQuA) to 0.00, mean −2.18. GEAR at 4 bits: −0.92 to +2.40. GEAR-L at 4 bits: −2.27 to +1.58.
- The per-token 2-bit "All Ave." of 7.67 is the mean of the six numeric cells; the three N.A. cells are left out, not counted as zero.
- Effective storage, 16 × KV size: KIVI 2-bit 3.47 bits per entry, GEAR-L (KIVI) 3.78, GEAR (KIVI) 4.42, KCVT 4-bit 4.34, GEAR-L (KCVT) 4.64, GEAR (KCVT) 4.96, KIVI 4-bit 5.47. "2-bit GEAR" occupies slightly more memory than plain 4-bit KCVT (27.6% against 27.1%) and scores 40.20 against 34.92. GEAR-L at 2 bits (23.6%) beats both 4-bit baselines (34.92 at 27.1%, 35.05 at 34.2%) at a smaller size.

**Table 2 (p.11), GSM8k 5-shot (LLaMA2-7B and LLaMA3-8B) and LongBench with LLaMA2-7B. † = taken from other papers.**

| Method | Bit | Ave. KV size (GSM8k) | 7B Acc | 8B Acc | QMSum Rouge | SAMSum Rouge | GovReport Rouge | 21 tasks Ave. KV | 21 tasks Ave. score |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 100% | 13.50 | 49.89 | 21.28 | 43.57 | 26.06 | 100% | 26.82 |
| Per-token Q., g=64 | 4 | 38.2% | 10.54 | 45.64 | 20.91 | 39.15 | **28.50** | 31.6% | 27.31 |
| KCVT Quant | 4 | 27.1% | 12.51 | 43.14 | 20.91 | 33.89 | 24.32 | 25.7% | 26.06 |
| KIVI, g=64, n_b=64 | 4 | 38.2% | **13.41** | 48.37 | 20.81 | 40.98 | 26.86 | 31.6% | 27.58 |
| GEAR-L (KCVT), r=4 | 4 | 30.4% | 12.51 | 47.23 | 21.18 | **41.39** | 26.93 | 27.3% | 27.65 |
| GEAR (KCVT), s=2%, r=4 | 4 | 32.4% | 13.19 | **49.43** | **21.28** | 41.32 | 26.97 | 29.3% | **27.80** |
| Per-token Q., g=64 | 2 | 25.7% | 0.08 | 0.83 | 19.78 | 40.31 | 25.50 | 17.5% | 27.69 |
| KIVI, g=32, n_b=128 | 2 | 34.9% | 12.74† | 42.54 | 20.50† | 42.71† | 25.72 | 19.7% | 27.83 |
| GEAR-L (KIVI, g=64), r=4 | 2 | 27.5% | 12.63 | 47.01 | **20.69** | 42.35 | 26.67 | 19.1% | **27.90** |
| GEAR (KIVI, g=64), s=2%, r=4 | 2 | 31.5% | **13.04** | **49.96** | 20.59 | **43.22** | **27.73** | 23.1% | 25.48 |

Reading [mine]: on LongBench almost every compressed row scores above FP16 (26.82), including 2-bit per-token quantization at 27.69, which collapses on GSM8k. The 21-task average does not separate the methods. The one row below FP16 besides 4-bit KCVT is GEAR at 2 bits, 25.48, the lowest score in the table. The text's 7.42-point gain over KIVI is 49.96 − 42.54 on LLaMA3-8B (p.12).

**Table 8 (p.27), GEAR against outlier-aware quantization, 2 bits, same setting as Table 1.**

| Method | Bit | KV size | L3-8B GSM8k | L3-8B AQuA | L3-8B BBH | L2-13B GSM8k | L2-13B AQuA | L2-13B BBH | Mistral GSM8k | Mistral AQuA | Mistral BBH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 100% | 54.21 | 38.19 | 53.66 | 30.34 | 21.65 | 40.79 | 42.84 | 35.04 | 47.92 |
| KIVI, g=64, n_b=64 | 2 | 21.5% | 30.17 | 25.36 | 30.92 | 16.60 | 17.72 | 29.43 | 23.35 | 22.44 | 31.28 |
| Outlier-A. (KIVI), s=2% | 2 | 24.5% | 36.01 | 36.22 | 36.59 | 18.19 | 18.90 | 33.21 | 37.64 | 22.44 | 36.29 |
| GEAR-L (KIVI), r=4 | 2 | 23.4% | 52.99 | 38.19 | **51.44** | 26.61 | 20.87 | 39.44 | 39.27 | 29.92 | 46.36 |
| GEAR (KIVI, g=64), s=2%, r=4 | 2 | 27.4% | **54.59** | **38.19** | 50.30 | **30.27** | **23.62** | **39.67** | **43.14** | **33.96** | **48.03** |

**Table 9 (p.27), average KV size per dataset and model.**

| Method | Bit | Ave. KV | L3-8B GSM8k | L3-8B AQuA | L3-8B BBH | L2-13B GSM8k | L2-13B AQuA | L2-13B BBH | Mistral GSM8k | Mistral AQuA | Mistral BBH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 16 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Per-token Q., g=64 | 4 | 34.2% | 35.2% | 33.0% | 34.4% | 35.2% | 33.0% | 34.4% | 35.2% | 33.0% | 34.4% |
| KCVT Quant | 4 | 27.1% | 26.7% | 27.2% | 27.2% | 27.5% | 26.7% | 27.2% | 27.5% | 26.7% | 27.2% |
| KIVI, g=64, n_b=64 | 4 | 34.2% | 35.2% | 33.0% | 34.4% | 35.2% | 33.0% | 34.4% | 35.2% | 33.0% | 34.4% |
| GEAR-L (KCVT), r=4 | 4 | 29.0% | 29.7% | 28.9% | 29.4% | 29.3% | 28.4% | 29.0% | 29.3% | 28.5% | 29.0% |
| GEAR (KCVT), s=2%, ρ=2% | 4 | 31.0% | 31.7% | 30.9% | 31.4% | 31.3% | 30.4% | 31.0% | 31.3% | 30.5% | 31.0% |
| Per-token Q., g=64 | 2 | 21.7% | 22.7% | 20.5% | 21.9% | 22.7% | 20.5% | 21.9% | 22.7% | 20.5% | 21.9% |
| KIVI, g=64, n_b=64 | 2 | 21.7% | 22.7% | 20.5% | 21.9% | 22.7% | 20.5% | 21.9% | 22.7% | 20.5% | 21.9% |
| GEAR-L (KIVI), r=4 | 2 | 23.6% | 25.0% | 22.7% | 24.1% | 24.5% | 22.2% | 23.7% | 24.5% | 22.2% | 23.7% |
| GEAR (KIVI), s=2%, r=4 | 2 | 27.6% | 29.0% | 26.7% | 28.1% | 28.5% | 26.2% | 27.7% | 28.5% | 26.2% | 27.7% |

**Table 10 (p.28), token dropping, GSM8k CoT accuracy with LLaMA2-7B.**

| Method | Bit | KV size | CoT Acc. |
|---|---|---|---|
| FP16 | 16 | 100% | 16.33 |
| H2O | 16 | 50% | 6.82 |
| GEAR (KCVT), s=2%, r=4 | 4 | 32.4% | 16.14 |

**Table 6 (p.25), efficiency on one V100 16 GB. LLaMA2-7B, input length 1000, generation length 500, 8-bit weights, 2-bit KV cache (pp.12-13).**

| Method (as printed) | Batch size | Time (s) | Peak memory (GB) | Throughput (token/s) |
|---|---|---|---|---|
| FP16 | 1 | 117 | 8.44 | 4.27 |
| FP16 | 2 | 118 | 9.94 | 8.47 |
| FP16 | 3 (max) | 120 | 11.44 | 12.5 |
| KIVI-2bit | 1 | 142 | 7.28 | 3.52 |
| KIVI-2bit | 4 | 148 | 8.49 | 13.51 |
| KIVI-2bit | 8 | 153 | 10.10 | 26.14 |
| KIVI-2bit | 12 | 155 | 11.71 | 38.71 |
| KIVI-2bit | 16 | 157 | 13.32 | 50.96 |
| KIVI-2bit | 18 (max) | 159 | 14.11 | 56.6 |
| GEARL-2bit | 1 | 122 | 7.28 | 4.1 |
| GEARL-2bit | 4 | 128 | 8.53 | 15.63 |
| GEARL-2bit | 8 | 134 | 10.13 | 29.85 |
| GEARL-2bit | 12 | 137 | 11.76 | 43.8 |
| GEARL-2bit | 16 | 140 | 13.37 | 57.14 |
| GEARL-2bit | 18 (max) | 142 | 14.16 | 63.38 |
| GEARL-2bit (second block) | 1 | 126 | 7.31 | 3.97 |
| GEARL-2bit (second block) | 4 | 139 | 8.64 | 14.38 |
| GEARL-2bit (second block) | 8 | 146 | 10.53 | 27.4 |
| GEARL-2bit (second block) | 12 | 153 | 12.06 | 39.22 |
| GEARL-2bit (second block) | 16 | 157 | 14.07 | 50.95 |
| GEARL-2bit (second block) | 18 (max) | 163 | 14.63 | 55.21 |

The table prints the label GEARL-2bit on two blocks. The second is GEAR: its maximum, 55.21, is the GEAR maximum in the Figure 3c legend.

Derived from Table 6 [mine]:
- Throughput is batch × 500 generated tokens / total time, prefill included (500/117 = 4.27, 9000/142 = 63.38).
- At equal batch size compression is slower than FP16. Batch 1: 117 s for FP16, 122 s for GEAR-L (+4%), 126 s for GEAR (+8%), 142 s for KIVI (+21%). The whole throughput gain comes from fitting 18 requests instead of 3.
- At batch 18 GEAR-L has 12% higher throughput than KIVI (63.38 against 56.6) and GEAR 2.5% lower (55.21). GEAR takes 15% longer than GEAR-L (163 s against 142 s).
- Memory per added request: 1.50 GB for FP16, 0.40 GB for KIVI and GEAR-L, 0.43 GB for GEAR. That is a 3.5× to 3.7× reduction, of the same order as the 3.6× to 4.6× implied by the KV sizes of Table 1, so the storage saving is physically realised and not simulated.
- Extrapolating the FP16 rows linearly to batch 18 gives 33.9 GB. That is 2.40× the 14.16 GB of GEAR-L and 2.32× the 14.63 GB of GEAR. The paper's 2.39× (p.23) rests on a measurement it does not print.

**Table 7 (p.26), maximum sequence length. LLaMA2-7B, batch 1, 8-bit weights, FlashAttention, V100.** FP16 KV cache: 5319. GEAR (KIVI), s=2%, r=4, 2-bit: 7291. [mine] A gain of 1972 tokens, 1.37×; at batch 1 the weights dominate memory.

**Printed values in figures.**
- Figure 1c (p.2), LLaMA3-8B, GSM8k-CoT, 2-bit accuracy: KCVT 2.93, per-token 3.56, KIVI 30.17, GEAR-L 52.99, GEAR 54.59; FP16 54.21. This is the only printed result for KCVT at 2 bits.
- Figure 3a (p.12): time shares as listed under Cost.
- Figure 3b legend (p.12), peak memory maxima in GB on the V100: FP16 11.4, KIVI 14.1, GEAR-L 14.3, GEAR 14.9.
- Figure 3c legend (p.12), throughput maxima in token/s: FP16 12.5, KIVI 56.6, GEAR-L 63.38, GEAR 55.21.
- Figure 5a legend (p.23), RTX Titan 24 GB, LLaMA2-7B, peak memory maxima in GB: FP16 20.43, KIVI 22.53, GEAR-L 22.62, GEAR-L Prefill 22.60, GEAR 23.01.
- Figure 5b legend (p.23), throughput maxima in token/s: FP16 113.29, KIVI 278.16, GEAR-L Prefill 267.32, GEAR-L 254.51, GEAR 232.74. GEAR-L Prefill applies the low-rank term to prefill tokens only (p.23). [mine] Against FP16 these are 2.46×, 2.36×, 2.25× and 2.05×. KIVI is the fastest compressed method here; GEAR-L is 8.5% and GEAR 16.3% below it. The input length, generation length, weight precision and batch sizes of this run are not stated.
- Figure 6 (p.26), composition of the compressed cache, Mistral-7B, GSM8k-CoT:

| Configuration | Quantized integer | Buffer | Sparsity | SZ FP16 | Low rank |
|---|---|---|---|---|---|
| GEAR (KIVI) | 43.8% | 24.9% | 14.0% | 11.0% | 6.3% |
| GEAR-L (KIVI) | 51.0% | 29.0% | - | 12.7% | 7.3% |
| GEAR (KCVT) | 75.6% | 6.7% | 12.1% | 0.1% | 5.4% |
| GEAR-L (KCVT) | 86.0% | 7.6% | - | 0.2% | 6.1% |

  With the KIVI backbone the full-precision buffer and the scales and zero-points together make up 36% to 42% of what is stored.

**Figures without printed values (visual reads, no numbers).**
- Figure 1a (p.2): L1 norm of the approximation error at 2 bits, LLaMA3-8B, GSM8k-CoT. Order from largest to smallest: KCVT (bar clipped by the axis), per-token, KIVI, GEAR-L, GEAR. The GEAR-L and GEAR bars are almost the same height. The axis does not start at zero.
- Figure 1b (p.2): L1 norm of the logit difference from FP16 over 60 generated tokens of one GSM8k example. KIVI stays in a high band from the first token. GEAR-L is lower. GEAR is drawn flat at zero for an initial stretch and then rises to roughly the GEAR-L level.
- Figure 2a (p.6): error against compression ratio for each technique alone, on the first-layer value cache of one GSM8k example with LLaMA2-7B. Quantization alone has the lowest error at low ratios and the steepest growth, and ends above both others; low-rank alone is worst at low ratios and flattest at high ratios; sparsity alone lies between and crosses above low-rank.
- Figure 2b (p.6): singular values of $R_h$ for four layer/head pairs of LLaMA2-7B. A steep drop over the first few indices, then a long, slowly decaying tail.
- Figure 2c (p.6): see Ablations.

## Ablations and sensitivity

All on LLaMA3-8B, GSM8k-CoT, 2 bits unless noted (Figure 4, p.14; text pp.13-14).

- **Rank and sparsity (Figure 4a).** Three curves: GEAR with $s=2\%$ and varying $r$, GEAR-L with varying $r$, GEAR with $r=4$ and varying $s$ from 0% to 10%. No values are printed. Visual read: both rank curves rise steeply from $r=0$ to $r=2$ and change little afterwards; GEAR-L at $r=8$ is visibly lower than at $r=4$ and $r=6$; the sparsity curve rises only slightly over the whole range. By definition [mine] the $r=0$ ends are plain KIVI (30.17, Table 1) and outlier-aware KIVI (36.01, Table 8), and the $s=0\%$ end is GEAR-L. The paper's reading (p.13): a small $s$ and $r$ suffice, larger values help little, removing the low-rank term hurts a lot, removing the sparse term hurts a little.
- **Low-rank against outliers (Table 8).** Outlier extraction alone improves on KIVI but stays far from FP16. Averages over the nine cells [mine]: KIVI 25.25, outlier-aware 30.61, GEAR-L 38.34, GEAR 40.20, FP16 40.52. So $S$ alone buys 5.4 points for 3.0 points of KV size, $L$ alone 13.1 points for 1.9, and adding $S$ on top of $L$ another 1.9 points for 4.0 (sizes from Tables 8 and 1). Per cell, GEAR minus GEAR-L at 2 bits ranges from −1.14 (LLaMA3-8B BBH) to +4.04 (Mistral AQuA); at 4 bits from −1.13 to +2.11, mean +0.78.
- **Which tokens get the correction (Figure 4b, GSM8k and AQuA, GEAR-L).** The low-rank term is applied to the $p\%$ most recent prefill tokens only, then to all prefill tokens, then to prefill and decode tokens. No values printed. Visual read: both curves change little over the first two settings, jump at the third (GSM8k far more than AQuA), plateau, and rise again when decode tokens are included. The endpoints are plain KIVI and full GEAR-L by definition [mine].
- **Compression ratio (Figure 4c).** Accuracy against KV size for Flexgen (per-token), KIVI, GEAR-L and GEAR. No values printed. GEAR and GEAR-L are each drawn at only two operating points and the baselines at three (marker count, not a printed value). Both baselines stay visibly below the GEAR points at every size shown, including a middle point whose bit-width is not stated.
- **Other backbones (Figure 2c, p.6).** Backbone, GEAR-L and GEAR bars for KCVT 4-bit, per-token 4-bit, KIVI 2-bit and outlier-aware 2-bit. No values printed. With the per-token 4-bit backbone both augmented bars stay visibly below the FP16 line. No table reports GEAR on a per-token backbone, or on KCVT at 2 bits.
- **Where the time goes**: Figure 3a, under Cost.
- **Not ablated**: the buffer size $n_b$; the power-iteration count; keys against values (one $b$, $s$, $r$ for both); rank per layer or head; the group size and residual length of GEAR's own KIVI backbone; any 3-bit configuration; the decode-phase rank.

## Limitations

**Stated by the authors (pp.15-16).** The rank is the same for every key and value matrix, which ignores that their importance differs across layers and heads. They say adaptive allocation of the low-rank budget helps further and leave it to future work. No numbers accompany this.

**Mine.**

Evaluation design:
- No seeds, no variance, no confidence intervals. Only the timing breakdown is an average of three trials (p.13). Algorithm 2 starts from a random matrix, so accuracy depends on a seed that is never reported.
- Sampling noise is large against the differences that are bolded. Independent-sample binomial standard errors: 1.4 points for GSM8k (1319 examples at 54%), 3.0 points for AQuA (254 examples at 38%, where one example is 0.39 points), 0.6 for BBH if it is a micro-average over 6511. Paired differences on the same items would be tighter; the paper reports neither.
- The GSM8k prompt is one fixed 8-shot prefix for all examples (p.28). Most of the roughly 900 prefill tokens are therefore the same in every test case, so the benchmark samples one compressed prefix many times, not many prompts.
- $s=2\%$, $r=4$, the backbone per bit-width and the group and buffer sizes are justified on the same GSM8k test set that Table 1 reports (Figure 4a). There is no held-out split.
- No perplexity and no aggregate logit-level metric. The compounding-error argument rests on one example (Figure 1b), and in that figure the KIVI curve is high from the first token and does not grow steadily. Whether the logits were compared under teacher forcing or free running is not stated. The GEAR curve is drawn flat at zero for an initial stretch, which lossy compression of the prefill cache should not produce; the plotted quantity or the compression schedule is under-specified.
- Largest model 13B. All accuracy runs use FP16 weights; the efficiency runs use 8-bit weights and report no accuracy.
- [FROM MEMORY] LLaMA3-8B and Mistral-7B use grouped-query attention with 8 key-value heads (the KIVI note records this for Llama-3-8B-Instruct and Mistral-7B-Instruct-v0.2). The paper's notation assumes $d=H\,d_H$ for the cache and never says how the head-wise split is done for such models.

Baselines:
- KIVI is run with $g=64$, $n_b=64$, not its published default of group 32 and residual 128 (KIVI note). The justification is KIVI's own ablation (p.10), which per the KIVI note covers one model on KIVI's GSM8k setting, varies one of the two parameters at a time, and never tests the pair 64/64. The comparison is still matched inside Table 1, because GEAR's 2-bit backbone is the same KIVI configuration.
- Table 2's 2-bit KIVI row uses the other configuration ($g=32$, $n_b=128$) and mixes copied and re-run cells. The text says 64/64 for both methods (p.10).
- The per-token baseline has exactly KIVI's KV size in every cell of Table 9, so it is charged a 64-token full-precision window. Whether it actually runs with one is not said.
- No calibrated baseline (KVQuant) and no 3-bit baseline at matched size except the unlabelled middle points of Figure 4c.
- H2O is compared on one model at one keep ratio (Table 10).
- In Table 2 the 2-bit per-token cells 0.08 (7B) and 0.83 (8B) are not marked †. The same two values appear in KIVI's Table 3 for Llama-2-7B under two different layouts (KIVI note). They are 1/1319 and 11/1319, so this may be a coincidence; I cannot tell.

Overhead:
- "2-bit" and "4-bit" name the backbone, not the stored size. See the effective bits under Table 1.
- The KV-size formula is not given, and the charges are not consistent across tables (storage accounting above). The storage precision of the low-rank factors is not stated.
- Figure 3's caption calls the overhead of the two added components negligible. Figure 3a puts them at 13% of wall-clock time for GEAR (sparsity 9, low rank 4) and quantization at another 7.
- The claim that GEAR-L is faster than KIVI because of a better streaming strategy (p.13) holds on the V100 and reverses on the RTX Titan (Figure 5b). Whose KIVI implementation was timed is not stated.
- The 2.39× peak-memory figure compares runs on two different GPUs and its FP16 operand is not printed.

Claims the tables do not support:
- That GEAR(-L) can bring any off-the-shelf quantizer to near-lossless accuracy (p.8, p.11). Tables cover two backbones. GEAR-L on KIVI at 2 bits is 2.2 points below FP16 on average and 5.1 below on Mistral AQuA. The per-token backbone appears only in Figure 2c and stays below FP16 there.
- That GEAR and GEAR-L are better or on par on the easier tasks (p.12). GEAR at 2 bits has the lowest LongBench average in Table 2, 25.48 against 27.83 for KIVI and 26.82 for FP16.
- That KIVI is near-lossless at 2 bits on GSM8k 5-shot for both models (p.12). On LLaMA3-8B it is 42.54 against 49.89, and the next sentence uses that same gap as GEAR's advantage.
- That GEAR gives up to 5.07× throughput (abstract). That is GEAR-L.
- That accuracy is near-lossless across various compression ratios (p.14). Two operating points per variant, no printed values.

Internal inconsistencies:
- GEAR-L (KIVI), 2-bit, LLaMA3-8B GSM8k is 52.62 in Table 1 and 52.99 in Table 8 and Figure 1c. The printed "All Ave." 38.34 matches 52.99 (38.343), not 52.62 (38.302).
- The text gives GEAR's 2-bit mean on LLaMA3-8B as 47.83 (p.11); the Table 1 cells average 47.69. The FP16 and KIVI means quoted beside it (48.69, 28.82) do match.
- Per-token 4-bit "All Ave." is printed 31.94; the cells average 31.87.
- KV sizes for the same configurations: 21.5 / 23.4 / 27.4% in Table 8, 21.7 / 23.6 / 27.6% in Tables 1 and 9.
- Table 9's KCVT row for LLaMA3-8B reads 26.7 / 27.2 / 27.2 where the other two models read 27.5 / 26.7 / 27.2.
- Table 9 labels the 4-bit GEAR row "s=2%, ρ=2%"; ρ is defined nowhere. [FROM MEMORY] Earlier arXiv versions specified the rank as a ratio ρ; this and Algorithm 2's "low rank fraction" look like leftovers. Not verified.
- Figure 3b's legend gives peak memory maxima of 14.3 (GEAR-L) and 14.9 (GEAR); Table 6 gives 14.16 and 14.63.
- BBH is 8-shot in the text (p.10) and 3-shot in Table 3. The text says 256 generated tokens (p.11); Table 3 gives 196 for AQuA and BBH. [FROM MEMORY] The standard BBH CoT prompts carry three exemplars per task.
- Table 10 gives GEAR (KCVT) a KV size of 32.4% for a CoT run on LLaMA2-7B; that is the 5-shot figure of Table 2. For the three models of Table 9 the GSM8k-CoT figure is 31.3% to 31.7%.
- Section 15 mentions MMLU prompts; MMLU is not evaluated.
- Several accuracy cells are not multiples of one example. With 254 AQuA examples (Table 3), seven of the 33 AQuA cells in Tables 1 and 8 are off the grid by 0.03 to 0.18: 21.05, 24.37, 24.05, 34.57, 10.54, 25.36, 33.96. With 1319 GSM8k examples, 13 of the 36 CoT values I checked (Tables 1, 8, 10 and Figure 1c) are off by 0.006 to 0.036, for example 30.34, 45.59, 54.76, 37.64, 16.33; deviations that small could be formatting. For AQuA, either some runs were scored on a different number of examples or the numbers are averages; the paper does not say.
- The objective is a Frobenius norm (Eq. 3) while the error evidence is reported in L1 norms (Figures 1a, 2a), with no normalisation defined.

## Relation to other work in this project

- **KIVI** (`KIVI.md`). GEAR takes KIVI's layout (keys per channel, values per token) and its residual window as the 2-bit backbone, and a coarse variant of it (KCVT) at 4 bits. It disputes KIVI's headline of near-lossless 2-bit quantization. Per the KIVI note, KIVI's own tables show a small 2-bit loss on GSM8k (Llama-2-13B 22.67 to 20.77, Mistral-7B 38.36 to 36.01). GEAR reports much larger losses for a KIVI configuration under 8-shot CoT prompts with longer generation: LLaMA2-13B 30.34 to 16.60, Mistral-7B 42.84 to 23.35 (Table 1). The two are not the same experiment: different prompt, group size 64 against 32, residual 64 against 128, possibly different checkpoints. On the one shared cell, FP16 Llama-2-7B GSM8k 5-shot, both papers print 13.50. The KIVI note also records that value reconstruction error is a poor proxy for attention-output error (KIVI Table 2: per-channel values have lower reconstruction error and about 14 times higher output error). GEAR's Eq. 3 is exactly such a reconstruction objective.
- **KVQuant** (`KVQuant.md`). Same per-vector dense-and-sparse idea as GEAR's Eq. 4, but with thresholds calibrated offline for keys, non-uniform levels fitted with Fisher weights on 16 calibration samples, pre-RoPE keys and the first token kept exact. GEAR keeps uniform levels and no calibration and adds the low-rank term. The KVQuant note records about 0.32 to 0.35 bits per entry for 1% outliers, about 32 bits each; GEAR's tables charge 16, 24 or 32 bits per outlier depending on the table [mine]. KVQuant reports that 0.1% outliers already repair most 2-bit perplexity; GEAR reports that 2% outliers alone do not repair 2-bit CoT accuracy (Table 8). Different quantizer and metric, so not a direct contradiction. GEAR excludes KVQuant from its baselines (p.10).
- **ZipCache** (`ZipCacheKV.md`). Uses GEAR as a 4-bit baseline at 3.00× and reports larger losses than GEAR does for itself: on GSM8k with CoT, 49.43 against FP16 55.88 for LLaMA3-8B, 39.42 against 41.62 for Mistral-7B, 25.40 against 28.05 for LLaMA2-13B (ZipCache Table 3 as recorded there). GEAR's own 4-bit GSM8k-CoT cells are within −0.91 and +0.55 of FP16 (Table 1). ZipCache's Table A also has GEAR's prefill 155% slower than FP16. The ZipCache note warns that baseline configurations and kernels are not given. One more observation [mine]: ZipCache's 49.43 for LLaMA3-8B has the same digits as GEAR's own Table 2 value for GEAR (KCVT) at 4 bits on GSM8k 5-shot, where FP16 is 49.89. I cannot tell whether that is a coincidence.
- **SKVQ** (`SKVQ.md`). Also argues that error accumulates along the sequence and keeps recent tokens exact, but spends its effort on the quantizer itself: channel reordering and calibrated clipping. GEAR leaves the quantizer alone and corrects its residual. Figure 4b here is the closest thing to SKVQ's window study and, as a visual read, does not show the benefit concentrated in the most recent prefill tokens.
- **KVTuner** (`KVTuner.md`). Chooses key and value bit-widths per layer offline, and argues keys need more bits than values. That is the budget-allocation direction GEAR names as its limitation; GEAR uses one $b$, $s$, $r$ for keys and values in all layers.
- **CommVQ, Coupled Quantization, QJL** (`CommVQ.md`, `CoupledQuantization.md`, `QJL.md`). These go to 1 to 3 bits by coding channels jointly or by sketching, and exploit the same dependence between channels that GEAR's low-rank term exploits in the residual. QJL's argument that per-block scales and zero-points cost 1 to 2 bits per number matches GEAR's motivation for KCVT (p.5) and the 11% to 13% SZ share in Figure 6.
- **SqueezeLLM and SpQR** (SqueezeLLM is in `OutlierSuppressionPlus.md`, a misfiled note; `SpQR.md`). GEAR cites SqueezeLLM as the source of the outlier idea (p.7). Both keep a sparse FP16 part beside a dense quantized part for weights, where the split is computed once offline. SpQR's note prices an outlier at about 32 bits.
- **ResQ** (`ResQ.md`). Also pairs low rank with quantization, in the opposite order: it picks a high-precision low-rank subspace of the signal from calibration PCA before quantizing. GEAR fits a low-rank correction to the residual after quantizing, per sequence, online.
- **Weight PTQ in general** (`GPTQ.md`, `AWQ.md`). The paper's position (pp.14-15) is that calibration- and Hessian-based weight methods are too slow for a tensor that changes at every step. [mine] For the textbook, GEAR is a data-free online activation quantizer whose correction terms play the role that error compensation plays in GPTQ, at the cost of extra stored tensors instead of adjusted weights.
- **LoftQ** is cited (p.6) for alternating quantization and SVD on the same kind of objective. There is no note on it in this project.

## Open questions and research hooks

1. **Is the low-rank gain mostly bias removal?** Replace $L_h$ by the token-constant term $\mathbf 1\mu_h^\top$ (per-channel mean of $R_h$, $d_H$ numbers per head and no $A_h$) and by its per-token counterpart. Measure the captured share of $\lVert R_h\rVert_F^2$ and task accuracy against SVD rank 1, 2, 4. If the mean captures most of it, the correction costs $1/n$ of the FP16 cache, against $r(1/d_H+1/n)$ for GEAR-L.
2. **Captured-energy map.** Report $\sum_{i\le r}\sigma_i^2/\sum_i\sigma_i^2$ per layer, head, key or value and bit-width, next to the white-noise ceiling $r(1/\sqrt{d_H}+1/\sqrt n)^2$. This tests the premise behind Figure 2b and gives the allocation signal the authors ask for.
3. **Attention-aware low rank.** Fit the key correction in the metric the logits see, $\lVert(K-\hat K)\Sigma_q^{1/2}\rVert_F$ with $\Sigma_q$ the second moment of prefill queries, and the value correction weighted by attention mass. Compare with plain Frobenius at equal size. KIVI's Table 2 says the proxy matters.
4. **Adaptive rank.** Fixed total budget, ranks set per layer and head from hook 2 or from KVTuner-style sensitivity. Compare with uniform $r=4$ on Table 1's tasks.
5. **Equal-size frontier with printed numbers.** GEAR (KIVI) "2-bit" at 27.6% against plain 3-bit KIVI and KCVT, KVQuant with 1% outliers, and SKVQ, on the same CoT tasks and with seeds. Figure 4c shows this for one model without values.
6. **One alternating round.** Re-quantize $X-L-S$ after $L$ is known, then refit $L$. This costs one extra quantization and SVD at prefill only. Does it close GEAR-L's 2-bit gap?
7. **Factor precision.** Store $A_h$, $B_h$ at 8 or 4 bits and measure the accuracy change. The printed sizes already look like half the FP16 cost.
8. **Basis reuse across buffer flushes.** Project the residual of new tokens onto the prefill basis $B_h$ so only $A$ grows. Overhead per decode token falls from $r(1/d_H+1/n_b)$ to $r/d_H$. Measure accuracy against a fresh basis per flush.
9. **Does the error compound?** Per-step KL divergence from FP16 logits over the full test set, teacher-forced and free-running, for KIVI, GEAR-L and GEAR. Test whether it grows with the step or is a constant offset.
10. **Interaction with weight quantization.** Repeat Table 1 with 4-bit and 3-bit weights (AWQ or GPTQ). Do weight error and KV error add, or compound?
11. **Clipping instead of storing outliers.** Clip at the same percentiles and store nothing. With the low-rank term present, how much of the gain from $S$ remains? Table 8 suggests $S$ is the expensive, low-yield part.
12. **Order of operations.** Low-rank fit of $X$ first, then quantize the remainder, against GEAR's quantize-then-fit. Figure 2a compares the techniques only in isolation.
13. **Grouped-query attention.** Head-wise rank per key-value head on 8-head caches against 32-head caches at the same total budget.
14. **Buffer size.** Sweep $n_b$ for accuracy, throughput and stored size, including the rounding of the per-channel outlier count when $n_b$ is small.

## Reproducibility

- **Code**: https://github.com/HaoKang-Timmy/GEAR (p.1). Not inspected.
- **Stated hyperparameters**: $b\in\{2,4\}$; $s=2\%$; $r=4$ for prefill, $r=2$ per decode block; KCVT backbone at 4 bits; KIVI backbone with $g=64$, $n_b=64$ at 2 bits (pp.9-10). Baselines: per-token $g=64$; KIVI $g=64$, $n_b=64$, and $g=32$, $n_b=128$ in Table 2's 2-bit row; H2O at 50% of tokens.
- **Inferred, not stated**: $n_b=20$ for the KCVT runs (matches Table 9 and Figure 6, see storage accounting).
- **Missing**: the power-iteration count; storage precision of $A_h$, $B_h$ and of sparse indices; the KV-size formula; rounding of the outlier count for short vectors; whether outlier positions are masked in the min-max; decoding strategy; seeds; answer extraction; exact checkpoints; LongBench truncation; hardware and batch size of the accuracy runs; configuration of the RTX Titan run; which KIVI implementation was timed.
- [FROM MEMORY] The public repository exposes the iteration count as a `loop` setting, with 3 in its example configuration. I could not check this against the PDF and am not certain of it.
- **Runtime**: Table 6 gives total times for 1000 input and 500 generated tokens on a V100 with 8-bit weights: 117 to 120 s for FP16, 122 to 142 s for GEAR-L, 126 to 163 s for GEAR, 142 to 159 s for KIVI. No compression-only timings and no latency per token are given.
- **Data**: GSM8k test (1319), AQuA (254), BBH (6511 in 23 subsets), LongBench (4750 in 21 tasks) (Tables 3-5). Prompts from Fu et al. (2023); one fixed 8-shot prompt for GSM8k, per-subset prompts for BBH (p.28). Figure 7 (p.28) shows one exemplar: question, a "think step by step" line, answer.
- **What can be re-derived from the PDF alone**: the method at the level of Algorithm 1 and Eq. 2-6. Not the reported KV sizes, and not accuracy to within the differences the tables bold, because of the missing items above.
