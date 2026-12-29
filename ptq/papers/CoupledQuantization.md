# KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization

- **PDF**: `ptq/inbox/pdf/CoupledQuantization.pdf` (read via page-marked text `ptq/inbox/text/CoupledQuantization.txt`)
- **Title on page 1**: "KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization"
- **Authors**: Tianyi Zhang (1), Jonah Yi (1), Zhaozhuo Xu (2), Anshumali Shrivastava (1,3)
- **Affiliations**: (1) Dept. of Computer Science, Rice University; (2) Dept. of Computer Science, Stevens Institute of Technology; (3) ThirdAI Corp.
- **Date / id as printed**: "May 8, 2024" under the author block; margin stamp `arXiv:2405.03917v1 [cs.LG] 7 May 2024`. No venue printed (preprint). [FROM MEMORY] later appeared at NeurIPS 2024; not stated in this PDF.
- **Filename vs. content**: filename matches the method name (Coupled Quantization, "CQ"). **Scope caveat for the sprint**: this is *KV-cache activation* quantization, not weight PTQ. Weights stay FP16 throughout. It is relevant to the sprint as (a) a vector-quantization / product-quantization argument for sub-2-bit regimes, (b) a Fisher-weighted k-means recipe inherited from SqueezeLLM, (c) a 1/2/4-bit comparison table.

## Read coverage

- 18 pages total. Read in full: pp. 1-12 main text, pp. 12-15 references, pp. 16-18 Appendix A.
- Appendix A (pp. 16-18) is figures only (Figs. 5-8); the extracted text contains captions and axis ticks only. Figures 1, 2, 4 on pp. 4, 5, 7 were read from extracted tick labels/data labels and captions, not visually. Figure 7/8 scatter plots and the heat maps themselves were **not inspected visually**.
- Tables 1-5 extracted cleanly (one cell per line); the numbers below were transcribed from them in column order.

## Core problem

KV cache size is `b x n x l x 2 x h x c` floats (batch, tokens, layers, key+value, heads, channels per head) (Sec. 2.1, p. 3). At long context / large batch it dominates GPU memory, and decoding is memory-bandwidth bound ("von Neumann bottleneck", Sec. 2.2, p. 3). Existing KV quantizers (KIVI [21], KVQuant [10]) quantize keys per-channel and values per-token, i.e. scalar quantization, and collapse below ~2 bits (p. 2). Claim: channels within one key/value head embedding are strongly dependent, so scalar codes waste bits; jointly coding groups of channels preserves quality down to 1 bit per float (16x compression).

## Mathematics

**Attention with cache (Eq. 1, p. 3).** For token $t$ in one head,

$$\mathrm{attention}(e_t) = \big[f_V(e_1)\ \dots\ f_V(e_t)\big]\ \mathrm{softmax}\!\Big(\big[f_K(e_1)\ \dots\ f_K(e_t)\big]^{\top} f_Q(e_t)\Big)$$

with $f_K,f_Q,f_V$ = linear projection plus positional encoding (RoPE).

**Scalar baseline (Eq. 2, p. 3).** Per channel $i$ of activation matrix $A$ (channels x tokens):

$$C_i^\star = \arg\min_{C\subset\mathbb{R},\,|C|=2^b} \big\lVert A_{i,*} - q(A_{i,*}) \big\rVert_2^2$$

**Information-theoretic motivation (Sec. 3.1, pp. 4-5).** Treat channels as random variables. With $H(X_1,X_2) = H(X_1)+H(X_2)-I(X_1;X_2)$ and $I\ge 0$:

$$H(X_1,X_2) \le H(X_1)+H(X_2) \quad\text{(Eq. 3)}$$

so the bit budget needed to code a group jointly is at most the sum of per-channel budgets; the gap is the mutual information. Generalising, $H(X_1..X_n)=\sum_i H(X_i) - \mathrm{TC}(X_1..X_n)$ where TC is total correlation [my restatement, not in the paper]. The paper does not give a rate-distortion bound; the argument is entropy-only and empirical.

**Entropy estimator (Eq. 4, p. 5).** Binning estimator [17]: each channel's support is split into 16 equal-width bins; joint entropy of $n$ channels

$$H(X_1,\dots,X_n) \approx -\sum_{x_1\in B_1}\cdots\sum_{x_n\in B_n} \hat p(x_1,\dots,x_n)\log_2 \hat p(x_1,\dots,x_n)$$

(The printed Eq. 4 omits the leading minus sign; the definition of $H$ on p. 4 has it.) Groups are non-overlapping sets of $c\in\{1,2,3,4\}$ contiguous channels; $c>4$ not estimated because the number of bins ($16^c$) needs exponentially more samples (p. 5).

**Coupled Quantization objective, uniform (Eq. 5, p. 7).** For group $i$ of $c$ contiguous channels, with code width $b$ bits per group:

$$C_i^\star = \arg\min_{C\subset\mathbb{R}^c,\,|C|=2^b} \big\lVert A_{ic:(ic+c-1),*} - \mathrm{cq}(A_{ic:(ic+c-1),*}) \big\rVert_F^2$$

$\mathrm{cq}$ maps each column (one token's $c$-vector) to its nearest centroid in L2. This is exactly k-means with $k=2^b$ in $\mathbb{R}^c$, solved with k-means++ init. Effective rate = $b/c$ bits per float. (The paper prints $C\in\mathbb{R}^c$ in Eq. 5 and $C\subset\mathbb{R}^c$ in Eq. 6; the latter is intended.)

**Fisher-guided objective (Eq. 6, p. 7).** Second-order expansion of the loss around the cached activation, with the Hessian replaced by the diagonal empirical Fisher $\mathrm{diag}(F)=g(A)\odot g(A)$, $g(A)=\partial L/\partial A$:

$$\Delta L \approx \tfrac12\,\delta^\top H\,\delta \approx \tfrac12\sum_k g_k^2\,\delta_k^2$$

The paper then *further* collapses the per-element weights within a group to one scalar per (group, token): the weight is the sum of the Fisher diagonal over the $c$ coupled entries, $w_{ij}=g(A_{ic:(ic+c-1),j})^\top g(A_{ic:(ic+c-1),j})$:

$$C_i^\star = \arg\min_{C\subset\mathbb{R}^c,\,|C|=2^b}\ \sum_j\ w_{ij}\ \big\lVert A_{ic:(ic+c-1),j} - \mathrm{cq}(A_{ic:(ic+c-1),j}) \big\rVert^2$$

This is weighted k-means with per-point scalar weights; centroid update is $\mu_m = \sum_{j\in S_m} w_{ij}a_j / \sum_{j\in S_m} w_{ij}$ [standard result, not written out in the paper]. Note the assignment step at inference is still plain unweighted nearest-centroid; only the centroid positions are importance-biased. Attributed to BRECQ [18] and SqueezeLLM [16] for scalar weight quantization, extended here to multi-channel groups (p. 7).

**Notation.** `CQ-<c>c<b>b`: $c$ channels share one $b$-bit code. CQ-2c8b = 4 bits/FPN, CQ-4c8b = 2 bits/FPN, CQ-8c8b = 1 bit/FPN, CQ-8c10b = 1.25 bits/FPN (p. 6, Table 1).

**Storage of centroids (Sec. 4.3, p. 11).** $l\times 2\times h\times c\times 2^b$ FP16 numbers ($c$ here = channels per head). Independent of the coupling width because (channels/group) x (centroid dim = group) cancels. Check: LLaMA-7b $32\cdot2\cdot32\cdot128\cdot256 = 67.11$M, matches Table 5.

## Algorithm (pseudocode, reconstructed from Sec. 3.2 / 3.2.1 / 4.3)

```
# Offline calibration (once per model)
run model on calibration set (16 x 2048 tokens, WikiText-2 train), FP16
for each layer l, each of {key, value}, each head h:
    A  <- cached activation matrix (channels x tokens); keys taken PRE-RoPE
    G  <- dL/dA (backprop of the training loss)           # Fisher-guided only
    for each group i of c contiguous channels:
        X <- A[i*c : i*c+c, :]                            # tokens as c-dim points
        w <- colsum(G[i*c : i*c+c, :] ** 2)               # or w = 1 for uniform CQ
        C[l,kv,h,i] <- weighted_kmeans(X, w, k = 2^b,
                         init = k-means++, iters = 100)   # on GPU

# Online (per new token)
for each layer, key and value, head, group i:
    code <- argmin_m || x_group - C[...,i][m] ||_2        # b-bit code stored
# At attention time
    x_hat_group <- C[...,i][code]                         # table lookup dequant
    (apply RoPE to dequantized keys, then standard attention)
```

Both keys and values use the same channel-coupled scheme (unlike KIVI/KVQuant key-per-channel / value-per-token) (p. 6).

## Empirical numbers

### Entropy / correlation evidence
- Fig. 1 (p. 4): LLaMA-7b, 262k tokens of WikiText-2, 16 bins; sum of marginal entropies grows linearly in group size 1-4, joint entropy sub-linearly. Panels are labelled Layer 1-4 (the body text on p. 5 says "three layers" - minor inconsistency). No numeric values recoverable from extraction.
- Fig. 2 (p. 5) and Figs. 5-6 (pp. 16-17): Pearson correlation matrices of the first 32 channels (keys pre-RoPE in Fig. 5) for all 32 LLaMA-7b layers; described as high-magnitude off-diagonal correlation. Figs. 7-8 (pp. 17-18): 2-D scatter plots of channel pairs for 4 layers. Heat maps/scatters not visually inspected.

### Fig. 4 (p. 7): LLaMA-7b, WikiText-2 PPL vs coupling width (data labels as extracted; uniform/Fisher series assignment inferred by matching the last value to Table 1)
| rate | config | Uniform CQ | Fisher-guided CQ |
|---|---|---|---|
| 1 bit | 1c1b | 2642.72 | 620.08 |
| 1 bit | 2c2b | 1614.02 | 28.39 |
| 1 bit | 4c4b | 883.60 | 10.47 |
| 1 bit | 8c8b | 32.12 | 8.09 |
| 2 bit | 1c2b | 204.56 | 6.37 |
| 2 bit | 2c4b | 24.46 | 6.08 |
| 2 bit | 4c8b | 6.86 | 5.97 |

FP16 baseline 5.68. The series assignment is my inference (8.09 and 5.97 equal the Table 1 CQ-8c8b / CQ-4c8b entries); verify against the figure before citing. Right-hand panels: quantization error $\lVert A-\mathrm{cq}(A)\rVert_F^2$ averaged over layers decreases with coupling; Fisher-guided centroids have *higher* raw error but lower PPL (p. 8 text).

### Table 1 (p. 8): WikiText-2 perplexity
| Method | Bits/FPN | LLaMA-7b | LLaMA-13b | LLaMA-2-7b | LLaMA-2-13b | Mistral-7b |
|---|---|---|---|---|---|---|
| FP16 | 16 | 5.68 | 5.09 | 5.12 | 4.57 | 4.76 |
| INT4 | 4.00-4.01 | 5.98 | 5.32 | 5.66 | 5.01 | 4.97 |
| INT4-gs128 | 4.16 | 5.77 | 5.16 | 5.32 | 4.71 | 4.82 |
| NF4 | 4.00-4.01 | 5.87 | 5.23 | 5.47 | 4.90 | 4.91 |
| NF4-gs128 | 4.16 | 5.77 | 5.17 | 5.30 | 4.71 | 4.83 |
| KVQuant-4b | 4.00-4.02 | 5.73 | 5.15 | 5.18 | 4.63 | 4.81 |
| KVQuant-4b-1% | 4.32-4.35 | 5.70 | 5.11 | 5.14 | 4.59 | 4.78 |
| **CQ-2c8b** | 4.00 | 5.70 | 5.11 | 5.14 | 4.59 | 4.79 |
| INT2 | 2.00-2.01 | 11779 | 69965 | 4708 | 3942 | 573 |
| INT2-gs128 | 2.14 | 37.37 | 41.77 | 117.88 | 93.09 | 51.96 |
| NF2 | 2.00-2.02 | 3210.5 | 5785.6 | 13601 | 4035.6 | 902.51 |
| NF2-gs128 | 2.14 | 351.23 | 141.19 | 634.59 | 642.44 | 252.85 |
| KVQuant-2b | 2.00-2.02 | 8.17 | 7.29 | 9.75 | 29.25 | 7.33 |
| KVQuant-2b-1% | 2.32-2.35 | 6.06 | 5.40 | 5.50 | 4.92 | 5.16 |
| **CQ-4c8b** | 2.00 | 5.97 | 5.32 | 5.42 | 4.81 | 5.11 |
| KVQuant-1b | 1.00-1.02 | 321.58 | 1617.40 | NaN | 4709.83 | 203.73 |
| KVQuant-1b-1% | 1.32-1.35 | 9.93 | 7.97 | 9.50 | 13.76 | 10.07 |
| **CQ-8c8b** | 1.00 | 8.09 | 7.02 | 7.75 | 6.55 | 7.25 |
| **CQ-8c10b** | 1.25 | 6.78 | 6.00 | 6.25 | 5.47 | 5.90 |

INT/NF/KVQuant rows (except 1b and 1b-1%) are copied from the KVQuant paper [10], not re-run (Table 1 caption).

### Table 2 (p. 9): C4 perplexity
| Method | Bits/FPN | LLaMA-7b | LLaMA-13b | LLaMA-2-7b | LLaMA-2-13b | Mistral-7b |
|---|---|---|---|---|---|---|
| FP16 | 16 | 7.08 | 6.61 | 6.63 | 6.05 | 5.71 |
| INT4 | 4.00-4.01 | 7.40 | 6.82 | 7.31 | 6.59 | 5.91 |
| INT4-gs128 | 4.16 | 7.16 | 6.67 | 6.87 | 6.20 | 5.76 |
| NF4 | 4.00-4.01 | 7.27 | 6.74 | 7.09 | 6.45 | 5.85 |
| NF4-gs128 | 4.16 | 7.16 | 6.66 | 6.86 | 6.20 | 5.77 |
| KVQuant-4b | 4.00-4.02 | 7.13 | 6.65 | 6.70 | 6.11 | 5.75 |
| KVQuant-4b-1% | 4.32-4.35 | 7.09 | 6.62 | 6.65 | 6.06 | 5.72 |
| **CQ-2c8b** | 4.00 | 7.11 | 6.64 | 6.67 | 6.09 | 5.74 |
| INT2 | 2.00-2.01 | 10892 | 100870 | 4708 | 4220 | 477 |
| INT2-gs128 | 2.14 | 43.49 | 56.25 | 113.49 | 97.04 | 50.73 |
| NF2 | 2.00-2.02 | 2850.1 | 4680.3 | 13081.2 | 4175.6 | 1102.3 |
| NF2-gs128 | 2.14 | 248.32 | 118.18 | 420.05 | 499.82 | 191.73 |
| KVQuant-2b | 2.00-2.02 | 10.28 | 9.05 | 15.16 | 43.77 | 8.40 |
| KVQuant-2b-1% | 2.32-2.35 | 7.38 | 6.83 | 7.06 | 6.38 | 6.08 |
| **CQ-4c8b** | 2.00 | 7.52 | 6.96 | 7.23 | 6.52 | 6.17 |
| KVQuant-1b | 1.00-1.02 | 168.90 | 1316.41 | 362.94 | 4223.37 | 127.07 |
| KVQuant-1b-1% | 1.32-1.35 | 11.18 | 9.56 | 16.04 | 22.87 | 10.53 |
| **CQ-8c8b** | 1.00 | 12.13 | 10.53 | 12.49 | 10.53 | 9.89 |
| **CQ-8c10b** | 1.25 | 9.12 | 8.23 | 9.03 | 8.01 | 7.46 |

Oddity as printed: INT2 LLaMA-2-7b is 4708 in both Table 1 and Table 2 (possibly a copy artefact from [10]; not explained).

### Table 3 (p. 10): zero-shot accuracy (WinoGrande / PIQA / ARC Challenge)
| Method | Bits/FPN | LLaMA-7b | LLaMA-13b | LLaMA-2-7b | LLaMA-2-13b | Mistral-7b |
|---|---|---|---|---|---|---|
| FP16 | 16 | 69.93 / 78.67 / 41.72 | 72.69 / 79.16 / 46.42 | 68.90 / 78.07 / 43.43 | 71.98 / 79.16 / 48.29 | 73.88 / 80.58 / 50.34 |
| KVQuant-4b | 4.00-4.02 | 69.53 / 78.62 / 42.32 | 72.61 / 79.22 / 45.99 | 67.96 / 77.86 / 42.75 | 71.59 / 78.94 / 46.67 | 73.88 / 80.58 / 49.06 |
| KVQuant-4b-1% | 4.32-4.35 | 70.72 / 78.40 / 41.38 | 73.40 / 79.16 / 46.76 | 68.67 / 78.07 / 43.17 | 72.30 / 79.27 / 47.87 | 73.72 / 80.74 / 49.91 |
| CQ-2c8b | 4.00 | 70.40 / 78.61 / 41.55 | 72.45 / 79.11 / 45.99 | 68.27 / 77.91 / 43.34 | 72.53 / 78.62 / 47.78 | 73.48 / 80.52 / 49.15 |
| KVQuant-2b | 2.00-2.02 | 53.59 / 72.47 / 32.00 | 59.35 / 74.81 / 34.47 | 51.70 / 63.38 / 22.44 | 51.30 / 65.40 / 24.66 | 63.46 / 75.46 / 38.57 |
| KVQuant-2b-1% | 2.32-2.35 | 68.03 / 77.69 / 38.74 | 71.43 / 78.51 / 45.14 | 67.64 / 76.60 / 41.47 | 70.17 / 78.51 / 44.97 | 70.80 / 79.65 / 47.53 |
| CQ-4c8b | 2.00 | 67.48 / 76.11 / 38.48 | 70.72 / 78.29 / 44.03 | 66.45 / 76.12 / 39.93 | 69.06 / 77.42 / 44.11 | 69.38 / 79.49 / 45.65 |
| KVQuant-1b | 1.00-1.02 | 50.51 / 53.26 / 21.76 | 48.46 / 53.54 / 21.33 | 50.91 / 53.37 / 20.65 | 49.41 / 50.92 / 21.67 | 49.80 / 54.73 / 19.88 |
| KVQuant-1b-1% | 1.32-1.35 | 56.67 / 71.38 / 29.69 | 61.01 / 75.46 / 35.32 | 57.77 / 69.91 / 31.48 | 57.30 / 70.89 / 32.59 | 58.17 / 73.83 / 33.19 |
| CQ-8c8b | 1.00 | 56.51 / 71.16 / 30.20 | 61.56 / 73.99 / 33.79 | 55.01 / 71.22 / 30.20 | 57.14 / 73.01 / 34.30 | 58.25 / 75.24 / 33.79 |
| CQ-8c10b | 1.25 | 60.46 / 73.45 / 33.28 | 65.27 / 75.90 / 37.12 | 59.19 / 73.07 / 34.64 | 62.98 / 74.37 / 38.74 | 63.93 / 77.31 / 39.59 |

Note: at 2 bits CQ-4c8b is **below** KVQuant-2b-1% on every one of the 15 cells of Table 3, although it uses 0.32-0.35 fewer bits. The paper's wording is "better or on par" (p. 10).

### Table 4 (p. 11): ablation, WikiText-2 PPL at 2 bits/FPN
| Model | Fisher | 1 ch | 2 ch | 4 ch |
|---|---|---|---|---|
| Mistral-7b | no | 97.76 | 16.29 | 5.42 |
| Mistral-7b | yes | 5.34 | 5.20 | 5.11 |
| LLaMA-2-13b | no | 890.42 | 171.96 | 6.62 |
| LLaMA-2-13b | yes | 6.06 | 4.91 | 4.81 |

### Table 5 (p. 11): centroid learning time and centroid parameter count
| Model | 2c8b | 4c8b | 8c8b | Centroid params (all three configs) |
|---|---|---|---|---|
| LLaMA-7b | 53 min | 28 min | 14 min | 67.11M (0.996%) |
| LLaMA-13b | 94 min | 44 min | 22 min | 104.86M (0.806%) |
| LLaMA-2-7b | 54 min | 28 min | 14 min | 67.11M (0.996%) |
| LLaMA-2-13b | 83 min | 44 min | 23 min | 104.86M (0.806%) |
| Mistral-7b | 13 min | 7 min | 4 min | 16.78M (0.232%) |

## Calibration setup and sensitivity

- Calibration: 16 sequences x 2048 tokens from the WikiText-2 **training** set, same set used for the re-run KVQuant baselines (p. 9). Calibration done once; evaluation on WikiText-2 test, C4, WinoGrande, PIQA, ARC Challenge.
- Evaluation context: max context of each model, 2048 (LLaMA), 4096 (LLaMA-2), 8192 (Mistral) (p. 9). Calibration length is 2048 regardless, so LLaMA-2 and Mistral are evaluated at contexts 2-4x longer than calibrated.
- **No calibration-sensitivity ablation** (no sweep over sample count, sequence length, dataset, or seed). The only indirect evidence is the WikiText-2 -> C4 transfer: gaps to FP16 widen out of domain. LLaMA-7b at 1 bit (CQ-8c8b): WikiText-2 8.09 vs FP16 5.68 (+2.41); C4 12.13 vs 7.08 (+5.05) (Tables 1, 2). On C4, CQ-8c8b loses to KVQuant-1b-1% for LLaMA-7b (12.13 vs 11.18) and LLaMA-13b (10.53 vs 9.56), while winning on WikiText-2; consistent with learned multi-channel codebooks being more calibration-distribution specific than scalar + outlier schemes. The paper does not comment on this.
- 32768 calibration tokens feed k-means with k=256 (or 1024 for 8c10b) in up to 8 dimensions per group: about 128 points per centroid at 8b, 32 per centroid at 10b [my arithmetic]. No discussion of codebook under-fitting.
- k-means: k-means++ init, 100 iterations, single GPU (p. 11). No seed variance reported.

## 2 vs 3 vs 4 bits (and below)

- **4 bits (CQ-2c8b)**: essentially lossless and indistinguishable from KVQuant-4b-1%: WikiText-2 PPL within 0.01 on all five models (Table 1); gap to FP16 is 0.02-0.03. Coupling buys little here; scalar non-uniform quantization is already adequate.
- **3 bits**: **not evaluated anywhere in the paper.** No 3-bit config (e.g. 2c6b, 4c12b) appears.
- **2 bits (CQ-4c8b)**: WikiText-2 PPL +0.24 to +0.35 over FP16 (5.97/5.32/5.42/4.81/5.11 vs 5.68/5.09/5.12/4.57/4.76). Beats dense-only KVQuant-2b by a wide margin (e.g. LLaMA-2-13b 4.81 vs 29.25) and beats KVQuant-2b-1% on WikiText-2, but **loses to KVQuant-2b-1% on C4 on all five models** (Table 2) and on all accuracy cells (Table 3).
- **1 bit (CQ-8c8b)**: PPL 8.09/7.02/7.75/6.55/7.25 on WikiText-2; usable but clearly degraded (+1.98 to +2.63). Accuracy drops substantially: e.g. LLaMA-7b WinoGrande 69.93 -> 56.51, ARC 41.72 -> 30.20 (Table 3). "Preserves model quality" in the abstract is a generous reading; the conclusion softens to "reasonably well" (p. 12).
- **1.25 bits (CQ-8c10b)**: 6.78/6.00/6.25/5.47/5.90 on WikiText-2, i.e. a 4x larger codebook recovers roughly half the 1-bit loss.
- The dominant trend: the benefit of coupling grows as the bit rate falls. At fixed 2 bits, uniform centroids go 204.56 -> 24.46 -> 6.86 with 1/2/4 coupled channels; at 1 bit 2642.72 -> 1614.02 -> 883.60 -> 32.12 with 1/2/4/8 (Fig. 4, series assignment inferred). At 1 bit, coupling alone (uniform, 8c8b = 32.12) is not enough; Fisher weighting is needed to reach 8.09.
- Fisher weighting matters most where coupling is weakest: Mistral-7b at 2 bits 97.76 -> 5.34 with no coupling, but only 5.42 -> 5.11 at 4 coupled channels (Table 4).

## Cross-layer / cross-block error interaction and propagation

- **Nothing explicit.** Centroids are learned independently per layer, per head, per channel group (Eq. 5/6). The paper does not say whether calibration activations for layer $l$ are collected with upstream KV caches already quantized or from a clean FP16 pass; the description ("saving the KV cache on a dataset") implies a single clean pass, i.e. no sequential error compensation.
- The only cross-layer signal is the Fisher weight: $g(A)=\partial L/\partial A$ is the gradient of the *final* training loss, so it encodes downstream sensitivity of each cached activation, but only to first order in the gradient, diagonal, and evaluated at the unquantized point.
- No per-layer breakdown of quantization error or of sensitivity; Fig. 4 reports error averaged over layers only. Figs. 5-6 show correlation structure for all 32 layers, but no quantitative per-layer statement is made.
- Interaction between key error (which perturbs attention logits through a softmax) and value error (which enters linearly) is not analysed; both get the same bit budget.

## Compute cost

- Hardware: 2x AMD EPYC 7742, 1.5 TB RAM, 4x NVIDIA A100 40GB (p. 8). Centroid learning uses a single GPU (p. 11).
- Learning time 4-94 min depending on model/config (Table 5); halves each time the coupling width doubles (fewer groups). Mistral-7b is ~4x cheaper, consistent with fewer KV heads (centroid count 16.78M vs 67.11M).
- Centroid storage: 0.232%-0.996% of model weights at 8-bit codes (Table 5). Table 5 does **not** list CQ-8c10b, which by the formula would be 4x larger (about 268M FP16 params, ~4% of LLaMA-7b) [my arithmetic].
- **No inference latency, throughput, or measured memory numbers at all.** The speed-up claim rests on the bandwidth-bottleneck argument in Sec. 2.2. Online encoding cost (nearest of 256/1024 centroids for every group of every head of every layer per token) is not measured.

## Hidden assumptions and implementation tricks

- Keys are quantized **pre-RoPE** (p. 6), as in KVQuant/KIVI. The sentence on p. 6 is ambiguous as written ("which increases the quantization difficulty by introducing more outliers" refers to RoPE, i.e. quantizing post-RoPE would be harder).
- Groups are fixed *contiguous* channels. No permutation, rotation, or learned grouping to maximise within-group mutual information; whether contiguity matters is untested.
- Bits/FPN excludes centroid storage, scale factors, zero points (p. 9). CQ's "1.00" is exact because it has no outliers or per-group metadata; KVQuant ranges include their overheads.
- Fisher weights are aggregated to one scalar per (group, token), not per element; needs a backward pass on calibration data, so the method is not gradient-free.
- All tokens appear to be quantized, with no full-precision recent-token window (as in KIVI's residual) and no special handling of the first/BOS token; not discussed either way.
- Baseline numbers for INT/NF/KVQuant-2b/4b are copied from [10]; only KVQuant-1b and 1b-1% were re-run by the authors.
- Model weights stay FP16; no experiment combines CQ with weight quantization.
- The method is product quantization [12] applied to KV activations with importance-weighted codebooks; the paper cites PQ only in Related Works (p. 12).

## Appendix findings

- Appendix A (pp. 16-18) contains only Figs. 5-8: full 32-layer correlation matrices (keys pre-RoPE, values) for the first 32 channels, and 2-D scatter plots of channel pairs for 4 layers. No additional tables, ablations, hyperparameters, or proofs. Main text refers to it as "Section 6 of the Appendix" (p. 5), but it is Appendix A.

## Contradictions with other work stated in the paper

- Against KIVI [21] and KVQuant [10]: those quantize keys channel-wise and values token-wise, motivated by key-channel outliers; CQ uses the same channel-coupled scheme for both and claims this is better at low bit widths (pp. 3, 6).
- Against dense-and-sparse outlier handling (KVQuant-1%, SqueezeLLM-style): the paper argues the sparse matrix multiply is inefficient on GPUs and that CQ matches it without outliers (pp. 9-10). Its own Table 2 and Table 3 show KVQuant-2b-1% ahead at 2 bits, so the claim holds on WikiText-2 perplexity only.
- Fisher-weighted centroids increase raw reconstruction error while lowering perplexity (p. 8), i.e. the paper explicitly rejects layer-wise MSE as the right proxy.

## Limitations and open questions

- No latency/throughput measurement despite efficiency being the headline motivation.
- No 3-bit point; no calibration-size, calibration-domain, or seed ablation; calibration and primary evaluation share a dataset (WikiText-2), and the out-of-domain C4 results are visibly weaker.
- No long-context or generation-quality evaluation (only PPL and three multiple-choice tasks), although long context is the motivating regime.
- Coupling width above 8 and codebooks above 10 bits unexplored; the trade-off between codebook size, calibration tokens, and encode cost is not characterised.
- Entropy evidence stops at 4 channels and uses a coarse 16-bin estimator; no estimate of how much total correlation remains at 8 channels.
- Open for weight PTQ: the same total-correlation argument motivates vector quantization of weights below 2 bits, but nothing here tests that. Whether Fisher-weighted VQ plus sequential (cross-layer) error compensation would close the 1-bit gap is not addressed.
- Unclear whether calibration activations are collected under upstream quantization; error accumulation across 32 layers at 1 bit is never measured.
