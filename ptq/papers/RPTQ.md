# RPTQ: Reorder-based Post-training Quantization for Large Language Models

- **PDF file:** `ptq/inbox/pdf/RPTQ.pdf` (read via page-marked text `ptq/inbox/text/RPTQ.txt`)
- **Title on page 1:** "RPTQ: Reorder-based Post-training Quantization for Large Language Models" -- matches the filename.
- **Authors (p.1):** Zhihang Yuan*, Lin Niu*, Jiawei Liu, Wenyu Liu, Xinggang Wang (corr.), Yuzhang Shang, Guangyu Sun, Qiang Wu, Jiaxiang Wu, Bingzhe Wu (corr.). (* equal contribution)
- **Affiliations (p.1):** Houmo AI (Yuan, Wu Q.); Huazhong University of Science & Technology (Niu, Liu J., Liu W., Wang); Illinois Institute of Technology (Shang); Peking University (Sun); Tencent AI Lab (Wu J., Wu B.).
- **Venue/date (p.1):** "Preprint. Under review." arXiv:2304.01089v4 [cs.CL], 17 May 2023.
- **Code (p.1):** https://github.com/hahnyuan/RPTQ4LLM

## Read coverage

- 18 PDF pages, all read: main text pp.1-10, references pp.10-12, appendix A.1-A.6 pp.13-18.
- Source was extracted text only. Figures 1, 2, 3, 5, 6 are images: only captions and embedded labels were read. Figures 4 and 7 are line plots: only axis ticks/legends survive in the text, so **no numeric values can be quoted from Figs. 4/7**.
- Tables 1-6 extracted as one value per line; I reassembled rows by column order. Values below follow that reassembly; row/column alignment looked consistent (counts match) but was not checked against the rendered PDF.
- The text file header mentions "Three-page excerpts: text/2304.01089/index.md"; the file nevertheless contains all 18 pages.

## Core problem

Activation quantization of LLMs below 8 bits. Claim (abstract, p.1; Sec. 1, p.2): the difficulty is not only outlier channels but **different value ranges across channels** (e.g. one channel in [-100,-50], another in [80,100]); a single per-tensor (s, z) wastes the grid on both. Evidence is Figure 1 (p.2), scatter of per-channel (max, min) for OPT decoder layers, plus Figs. 5-6 (pp.16-17) for OPT-30b / OPT-66b. Prior LLM methods (LLM.int8(), SmoothQuant, GPTQ, ZeroQuant variants) "can only achieve the quantization of activations to 8 bits" (Sec. 2.2, p.3).

Motivation is memory, in particular the key/value cache, which the paper says can exceed 100x the weight memory (Sec. 1, p.1) and dominates at large batch/sequence (Table 6, p.15).

## Mathematics

Uniform quantizer (Eq. 1, p.4):

$$x_q = Q_k(x,s,z)=\mathrm{clamp}\big(\mathrm{round}(x/s)+z,\,-2^{k-1},\,2^{k-1}-1\big),\qquad \hat x = s(x_q - z).$$

Min-Max parameters for a group $X$ sharing (s, z) (Eq. 2, p.4):

$$s=\frac{X_{\max}-X_{\min}}{2^k},\qquad z=-\mathrm{round}\!\Big(\frac{X_{\max}+X_{\min}}{2s}\Big).$$

(As printed the denominator is $2^k$, not $2^k-1$.)

Per-channel statistics over calibration tensor $X\in\mathbb{R}^{B\times N\times C}$ (Eq. 3, p.5):

$$X_{\min}=\min_{n}\min_{b}X_{b,n},\qquad X_{\max}=\max_{n}\max_{b}X_{b,n}\in\mathbb{R}^{C}.$$

K-means on the 2-D points $(X_{\min,i},X_{\max,i})$ gives index sets $S_1,\dots,S_g$ partitioning $\{1..C\}$; concatenate $S=[S_1,\dots,S_g]$ and reorder $\tilde X_{:,:,i}=X_{:,:,S_i}$ (Sec. 4.1, pp.5-6). Each cluster gets its own Min-Max (s, z).

Why reordering is free (Sec. 4.2, pp.6-7): a linear layer $Y=XW$ with input permutation $P_{in}$ and output permutation $P_{out}$ satisfies $\tilde Y=\tilde X\tilde W$ where $\tilde W$ is $W$ with columns permuted by the input index and rows by the output index. Since $\tilde W$ is precomputed, runtime cost is zero. The remaining permutation (residual stream to first reordered tensor) is folded into LayerNorm's write address.

Constraints:
- Residual add requires the residual stream to stay in original order, so the outputs of out-proj and FC2 are **not** reordered (p.7).
- QK MatMul $X^Q (X^K)^\top$ sums over the channel dimension, so Q and K must share one index: cluster on the 4-D point $(X^Q_{\max,i},X^Q_{\min,i},X^K_{\max,i},X^K_{\min,i})$ (p.7).

Cluster-wise integer arithmetic (App. A.4, p.14). With per-cluster $(s^X_i,z^X_i)$ and per-output-channel, per-cluster $(s^W_i,z^W_i)$:

$$\hat X_i=s^X_i(X_{q,i}-z^X_i),\quad \hat W_i=s^W_i(W_{q,i}-z^W_i)\quad\text{(Eq. 7)}$$

Expanding $\hat X_i\hat W_i$:

$$Y_{q,i}=\tilde X_{q,i}\tilde W_{q,i}-z^X_i\tilde W_{q,i}-z^W_i\tilde X_{q,i}+z^X_i z^W_i\quad\text{(Eq. 9)},\qquad Y=\sum_{i=1}^{g}s^X_i s^W_i\,Y_{q,i}\quad\text{(Eq. 10)}.$$

So an integer MatMul must be split into $g$ partial accumulations, each rescaled in floating point before summing: the cost of $g$ clusters is $g$ rescale-and-add steps per output, not a single integer dot product.

Weight objective used for the weight side (App. A.3, Eq. 4, p.13): $\arg\min_{\hat W}\|XW-X\hat W\|_2^2$ (GPTQ, which the paper spells "GPTQ" = GPTQ [15]).

## Algorithm (pseudocode, reconstructed from Sec. 4, Sec. 5.1, App. A.3)

```
Input: FP model, calibration set (256 samples), bit-widths (kW, kA), cluster counts
       g = 32 for R1, R4, R5 ; g = 4 for R2, R3   (Sec. 5.4, p.9)
for each transformer layer:
    run calibration data; record per-channel min/max of each quantized input activation
    R1: K-means(min,max) of LayerNorm-1 output  (input to Q/K/V proj)
    R2: per head, K-means on (Qmax,Qmin,Kmax,Kmin) -> shared index for Q and K
    R3: per head, K-means for V-proj output / input to out-proj
    R4: K-means for LayerNorm-2 output (input to FC1)
    R5: K-means for FC1 output / activation-function output (input to FC2)
    fuse R1, R4 into the LayerNorm write offsets
    permute W_Q, W_K, W_V, W_O, W_FC1, W_FC2 rows/cols by the matching indices
        (out-proj and FC2 outputs left in original order for the residual add)
    per cluster: Min-Max asymmetric (s, z) for activations, static
    weights: reorder first, then run GPTQ on each input cluster of weights (App. A.3)
LayerNorm output and softmax output are kept at 8 bits (Sec. 5.1, p.7)
```

The R1-R5 placement is read off the labels of Figure 3 (p.6); the figure itself was not viewable, so the exact tensor each index attaches to is my reading of the label order.

## Empirical numbers

### Table 1 (p.7): perplexity, RPTQ, WikiText2 / PTB / C4

| Config | OPT-1.3b | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | OPT-175b |
|---|---|---|---|---|---|---|
| FP16 | 14.63 / 16.96 / 14.72 | 10.86 / 13.09 / 11.74 | 10.13 / 12.34 / 11.20 | 9.56 / 11.84 / 10.69 | 9.34 / 11.36 / 10.28 | 8.34 / 12.01 / 10.13 |
| W4A16 | 14.78 / 17.21 / 14.92 | 11.18 / 13.62 / 12.07 | 10.29 / 12.45 / 11.27 | 9.55 / 11.91 / 10.74 | 9.30 / 11.42 / 10.31 | 8.37 / 12.31 / 10.26 |
| W4A8 | 15.39 / 17.79 / 15.48 | 11.21 / 13.74 / 12.11 | 10.90 / 13.40 / 11.62 | 10.22 / 12.41 / 11.01 | 9.46 / 11.73 / 10.57 | 8.43 / 12.24 / 10.49 |
| W4A4 | 16.88 / 19.23 / 16.55 | 12.00 / 15.17 / 12.85 | 12.74 / 15.76 / 14.71 | 11.15 / 14.11 / 13.48 | 12.23 / 18.87 / 15.93 | 10.60 / 15.59 / 12.28 |
| W4A4KV | 15.26 / 17.65 / 15.37 | 11.26 / 13.44 / 12.03 | 10.59 / 12.80 / 11.54 | 9.99 / 12.18 / 11.01 | 9.75 / 11.64 / 10.61 | 8.40 / 12.38 / 10.54 |
| W4A3KV | 17.22 / 19.94 / 16.92 | 11.92 / 14.13 / 12.61 | 11.15 / 13.90 / 12.04 | 11.62 / 14.95 / 11.96 | 10.88 / 14.69 / 11.36 | 9.39 / 13.45 / 11.27 |
| W3A3KV | 18.45 / 21.33 / 18.26 | 12.42 / 14.48 / 13.13 | 11.47 / 14.08 / 12.41 | 11.76 / 14.98 / 12.22 | 11.47 / 15.03 / 11.75 | 10.03 / 13.82 / 11.30 |

"KV" = only the key and value caches are quantized at the A bit-width (Sec. 5.2, p.8).

### Table 2 (p.8): zero-shot accuracy, OPT-1.3b / 6.7b / 13b / 30b / 66b (no 175b)

| Config | LAMBADA | PIQA | ARC-Easy | ARC-Challenge | OpenBookQA | BoolQ |
|---|---|---|---|---|---|---|
| FP16 | 57.98 / 61.84 / 68.60 / 71.41 / 67.14 | 72.47 / 74.53 / 76.87 / 78.01 / 78.12 | 51.05 / 58.03 / 61.91 / 65.31 / 64.68 | 29.69 / 33.61 / 35.66 / 38.05 / 38.99 | 33.00 / 38.00 / 39.00 / 40.20 / 41.60 | 57.73 / 67.03 / 65.90 / 70.45 / 70.85 |
| W4A16 | 57.46 / 60.78 / 68.50 / 71.37 / 67.06 | 71.59 / 74.80 / 76.93 / 78.29 / 78.18 | 51.17 / 57.02 / 61.82 / 65.10 / 64.89 | 30.03 / 32.59 / 35.49 / 37.96 / 38.99 | 31.80 / 37.40 / 39.20 / 40.60 / 42.00 | 58.99 / 59.72 / 66.66 / 70.70 / 70.55 |
| W4A8 | 52.39 / 67.35 / 62.44 / 64.99 / 67.02 | 69.69 / 75.89 / 75.46 / 76.93 / 77.52 | 48.35 / 60.18 / 60.94 / 63.46 / 64.60 | 26.36 / 34.04 / 35.58 / 37.45 / 38.82 | 32.40 / 38.00 / 38.60 / 39.40 / 41.80 | 46.88 / 65.93 / 66.57 / 70.64 / 71.07 |
| W4A4 | 49.34 / 64.93 / 60.23 / 63.92 / 68.50 | 68.66 / 75.40 / 73.55 / 76.16 / 77.14 | 47.55 / 56.90 / 58.41 / 62.12 / 63.76 | 25.85 / 34.30 / 33.95 / 36.17 / 37.20 | 32.60 / 38.40 / 38.00 / 38.60 / 42.00 | 41.37 / 65.44 / 58.47 / 67.70 / 70.24 |
| W4A4KV | 52.90 / 67.39 / 62.77 / 64.89 / 69.99 | 69.26 / 76.00 / 74.42 / 76.65 / 76.98 | 47.76 / 57.74 / 58.54 / 63.59 / 63.67 | 27.64 / 33.95 / 34.21 / 37.37 / 37.71 | 32.60 / 38.40 / 38.00 / 39.80 / 41.60 | 43.33 / 62.11 / 62.47 / 68.22 / 70.79 |
| W4A3KV | 47.02 / 64.97 / 61.05 / 59.20 / 66.23 | 68.22 / 75.73 / 73.23 / 67.46 / 74.21 | 46.29 / 56.69 / 56.10 / 48.44 / 59.00 | 26.02 / 33.95 / 33.95 / 30.71 / 36.77 | 32.80 / 36.80 / 37.00 / 34.00 / 39.40 | 42.84 / 61.31 / 57.76 / 61.74 / 67.06 |
| W3A3KV | 42.84 / 64.11 / 60.02 / 58.33 / 65.28 | 68.22 / 74.64 / 74.10 / 67.51 / 75.13 | 44.02 / 55.59 / 53.74 / 50.42 / 57.65 | 26.53 / 32.16 / 32.50 / 30.71 / 34.98 | 28.40 / 35.20 / 37.20 / 32.40 / 38.60 | 46.23 / 60.79 / 65.07 / 63.08 / 67.49 |

(All values are percentages.)

### Table 4 (p.13, App. A.2): RPTQ vs SmoothQuant, perplexity WIKI / PT / C4

| Config | Method | OPT-1.3b | OPT-6.7b | OPT-13b | OPT-30b |
|---|---|---|---|---|---|
| W4A8 | SmoothQuant | 16.89 / 19.35 / 16.26 | 11.62 / 14.04 / 12.47 | 12.55 / 14.73 / 12.2 | 9.96 / 12.12 / 11.01 |
| W4A8 | RPTQ | 15.39 / 17.79 / 15.48 | 11.21 / 13.74 / 12.11 | 10.90 / 13.40 / 11.62 | 10.22 / 12.41 / 11.01 |
| W4A4 | SmoothQuant | 68.25 / 68.44 / 53.77 | 51.19 / 67.14 / 73.44 | 235.38 / 285.85 / 187.96 | 18435.66 / 70175.91 / 11297.63 |
| W4A4 | RPTQ | 16.88 / 19.23 / 16.55 | 12.00 / 15.17 / 12.85 | 12.74 / 15.76 / 14.71 | 11.15 / 14.11 / 13.48 |
| W4A4KV | SmoothQuant | 19.45 / 22394 (sic) / 18.46 | 12.68 / 16.13 / 13.72 | 11.62 / 16.44 / 12.21 | 11.61 / 15.43 / 11.74 |
| W4A4KV | RPTQ | 15.26 / 17.65 / 15.37 | 11.26 / 13.44 / 12.03 | 10.59 / 12.80 / 11.54 | 9.99 / 12.18 / 11.01 |

"22394" is what the extracted text shows for SmoothQuant W4A4KV OPT-1.3b PT; likely a dropped decimal point (22.394) but I cannot confirm from the text.

### Table 5 (p.13): RPTQ vs PEG at W4A4, perplexity WIKI / PT / C4

| Method | OPT-1.3b | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b |
|---|---|---|---|---|---|
| PEG | 19.18 / 22.44 / 18.57 | 12.30 / 15.04 / 13.61 | 14.28 / 17.78 / 19.92 | 17.87 / 34.94 / 45.43 | 15.57 / 23.59 / 20.36 |
| RPTQ | 16.88 / 19.23 / 16.55 | 12.00 / 15.17 / 12.85 | 12.74 / 15.76 / 14.71 | 11.15 / 14.11 / 13.48 | 12.23 / 18.87 / 15.93 |

PEG is given "the same group settings ... as in RPTQ" (App. A.2, p.13). PEG beats RPTQ on OPT-6.7b PT (15.04 vs 15.17).

### Table 3 (p.9): memory (GB), selected cells

| Model | Config | B=1, L=2048 | B=1, L=8192 | B=64, L=2048 | B=64, L=8192 |
|---|---|---|---|---|---|
| OPT-30b | W16A16 | 59.4 | 68.1 | 242.0 | 798.6 |
| OPT-30b | W4A16 | 17.0 | 25.7 | 199.6 | 756.2 |
| OPT-30b | W4A4 | 14.9 | 17.3 | 64.5 | 215.4 |
| OPT-30b | W3A3KV | 11.3 | 13.5 | 56.8 | 195.3 |
| OPT-175b | W16A16 | 335.4 | 363.8 | 932.0 | 2750.1 |
| OPT-175b | W4A16 | 91.0 | 119.4 | 687.5 | 2505.6 |
| OPT-175b | W4A8 | 86.3 | 100.7 | 389.0 | 1311.6 |
| OPT-175b | W4A4 | 84.0 | 91.4 | 239.8 | 714.6 |
| OPT-175b | W4A4KV | 84.1 | 92.1 | 251.0 | 759.6 |
| OPT-175b | W4A3KV | 83.6 | 89.8 | 214.6 | 614.1 |
| OPT-175b | W3A3KV | 63.2 | 69.4 | 194.3 | 593.7 |

Full table also has B=8 and L=4096 columns and OPT-66b rows. Text summary (p.9): W4A8 ~63% reduction, W4A4 ~75%, W4A4KV ~73%, W3A3KV ~80%. Observation: at B=64, L=8192 weight-only quantization (W4A16) saves under 9% on OPT-175b (2750.1 -> 2505.6).

### Table 6 (p.15, App. A.6): memory share Weight / K-V / Dynamic

- OPT-175b FP16: 97.18% / 2.68% / 0.14% at B=1, L=2048; 11.85% / 83.78% / 4.37% at B=64, L=8192.
- OPT-1.3b FP16: 85.35% / 12.12% / 2.53% at B=1, L=2048; 2.23% / 80.89% / 16.88% at B=64, L=8192.
- OPT-175b W4A16 at B=64, L=8192: 3.25% / 91.95% / 4.79% (K/V cache is ~92% of memory once weights are 4-bit).

## Calibration setup and sensitivity

- **Data:** "256 samples randomly selected from WikiText2, Pen Treebank, and C4" (Sec. 5.1, p.7). Not stated whether this is 256 total or 256 per dataset, nor whether each evaluation set uses its own calibration data.
- **Sequence length:** not stated anywhere in the PDF.
- **Statistic:** absolute per-channel min and max over all samples and tokens (Eq. 3) -- an extreme-value statistic, so inherently sensitive to individual calibration samples. No percentile/MSE clipping.
- **Sensitivity evidence:**
  - Fig. 4 (p.9): perplexity vs number of clusters (x ticks 1, 2, 4, 8, 16, 32) for each of R1-R5 under **W16A4** on OPT-1.3b and OPT-6.7b. Text: perplexity "generally decreases" with more clusters, but R2 fluctuates (Sec. 5.4, p.9).
  - Fig. 7 (p.18, App. A.5): same ablation for OPT-6.7b and OPT-13b with **128 vs 256** calibration samples. Text says fluctuations appear in PT and C4 within R2 and R3 and hypothesises too little calibration data.
  - **Internal inconsistency:** Sec. 5.4 (p.9) says "We have found that increasing the size of the calibration dataset is helpful in alleviating this issue", while App. A.5 (p.14) says a larger calibration set was too costly "which is why we have not yet conducted this experiment in this paper". The only evidence is the 128 vs 256 comparison in Fig. 7, whose values I could not read.
  - No seed variance, no cross-dataset calibration transfer, no sample-count sweep beyond 128/256.
- Note that the fluctuating indices (R2, R3) are exactly the ones clustered per attention head with only 4 clusters, i.e. K-means over few points per head.

## 2 / 3 / 4-bit behaviour

- **No 2-bit results anywhere.**
- **3-bit:** only as W4A3KV and W3A3KV, i.e. 3-bit applies to the K/V cache only (and to weights in W3). There is **no full A3 result**; the headline "3-bit activation ... for the first time" (abstract, p.1; conclusion, p.10) refers to K/V-cache quantization.
- **4-bit, full activations (W4A4):** degrades non-monotonically with size. PPL gap to FP16 on WIKI/PT/C4: OPT-6.7b +1.14/+2.08/+1.11; OPT-66b +2.89/+7.51/+5.65; OPT-175b +2.26/+3.58/+2.15 (computed from Table 1).
- **4-bit, K/V only (W4A4KV):** near W4A8 quality everywhere; OPT-175b 8.40/12.38/10.54 vs FP16 8.34/12.01/10.13.
- **4 -> 3 bits on K/V (W4A4KV -> W4A3KV):** OPT-175b WIKI 8.40 -> 9.39; OPT-30b 9.99 -> 11.62; OPT-66b 9.75 -> 10.88. Zero-shot shows a cliff specifically on OPT-30b: PIQA 76.65% -> 67.46%, ARC-Easy 63.59% -> 48.44%, OpenBookQA 39.80% -> 34.00% (Table 2), larger than on 13b or 66b. Not discussed in the text.
- **W4 -> W3 at A3KV:** small extra loss (OPT-175b WIKI 9.39 -> 10.03) and occasionally better accuracy (BoolQ 13b: 57.76% -> 65.07%), suggesting noise in the zero-shot numbers.
- A8 is itself not lossless: OPT-13b W4A16 10.29 -> W4A8 10.90 (WIKI); LAMBADA OPT-13b 68.50% -> 62.44%, OPT-30b 71.37% -> 64.99%.

## Cross-layer / cross-block error and propagation

- **No analysis of error propagation or accumulation.** No per-layer error plots, no block-wise reconstruction, no discussion of whether calibration statistics for layer l are collected with layers < l already quantized.
- The only cross-layer structure considered is exact: permutation consistency through the residual stream (out-proj and FC2 outputs stay unpermuted) and Q/K shared indices (Sec. 4.2, p.7).
- Weight quantization is layer-wise GPTQ on the reordered weights (Eq. 4), with X "collected using a calibration dataset"; whether X is the quantized-activation input is not stated.
- Indirect hints of accumulation: W4A4 is worse on OPT-66b than on OPT-30b or OPT-175b (Table 1); the paper says "larger networks are more sensitive to the number of clusters. For instance, if the number of clusters is set to 1, larger networks may crash" (Sec. 5.4, p.9); SmoothQuant W4A4 blows up with depth/size (68.25 at 1.3b -> 18435.66 at 30b, Table 4). The paper attributes this to larger range differences in bigger models (App. A.2, p.13), not to error accumulation; neither explanation is tested.

## Compute cost

- Hardware: "a server equipped with 8 Nvidia A6000 GPUs" (Sec. 5.1, p.7).
- No quantization wall-clock, no inference latency or throughput, no measured memory (Table 3 appears to be computed, not measured -- the paper does not say).
- Larger calibration sets were declared too expensive in memory/compute (App. A.5, p.14).

## Hidden assumptions and implementation tricks

- LayerNorm output and softmax output are held at **8 bits** even in "A4"/"A3" settings (Sec. 5.1, p.7). So "W4A4" is not uniformly 4-bit.
- R2 and R3 are computed **per attention head** (Sec. 5.1, p.7), with 4 clusters each; R1/R4/R5 use 32 clusters (Sec. 5.4, p.9). Per-head reordering overhead is called "substantial" for many heads.
- Reorder-into-LayerNorm assumes a runtime where LayerNorm can write to offset addresses (described in DRAM terms, p.6) -- a hardware/accelerator assumption, not something demonstrated.
- 3-bit integers are not supported on GPUs; values are cast to 4- or 8-bit types (App. A.4, p.14), so the reported 3-bit memory figures are not realisable on stock GPUs.
- Integer inference needs per-cluster partial sums with float rescaling (Eq. 10); with g=32 that is 32 partial accumulators per linear layer. Cost not measured.
- Weights also get per-input-cluster quantization parameters per output channel (App. A.4), so the weight quantizer is finer than plain per-channel GPTQ: "W4" in this paper is not directly comparable to GPTQ's W4.
- Static quantization, asymmetric Min-Max, no clipping search.
- Only OPT (pre-LN decoder) is evaluated; no LLaMA/BLOOM despite being cited.
- Ablation (Figs. 4, 7) is run at W16A4, not at the W4 settings of the main tables.

## Buried in appendices

- App. A.2 / Table 4: SmoothQuant at W4A8 is **better** than RPTQ on OPT-30b (9.96/12.12 vs 10.22/12.41 on WIKI/PT; C4 tied at 11.01). RPTQ's advantage is at A4.
- Table 5: PEG with RPTQ's group settings is close on OPT-6.7b (12.30/15.04/13.61 vs 12.00/15.17/12.85) and diverges at 30b (17.87/34.94/45.43). The differentiator vs PEG is therefore K-means on (min,max) versus uniform range-sorted groups, and it matters mostly on large models.
- App. A.3 expands RPTQ as "Random Perturbation Training Quantization" -- an evident drafting error, the method has no random perturbation.
- App. A.4: weights are clustered along the input dimension and quantized per cluster (see above).
- App. A.5: admits the calibration-size experiment has not been done at scale.
- Table 6: under W4A4KV the "Dynamic" share rises (e.g. OPT-175b B=64, L=8192: 13.44% vs 7.99% for W4A4), consistent with temporary activations staying at higher precision in the KV-only schemes.

## Contradictions / disagreements the paper itself states

- Versus LLM.int8() and SmoothQuant: outliers are not the sole problem; range differences across channels are (abstract; Sec. 1, p.2). SmoothQuant "may not be effective in addressing the high variance of value range across channels" and "may also lead to issues with weight quantization" (Sec. 3.2, p.5).
- Versus VSQ (per-vector scaling): parameter computation/storage overhead is significant (p.5).
- Versus PEG/"PGQ" [3]: only considers dynamic range and uses uniformly divided groups, "less efficacious for LLMs" (Sec. 2.2, p.3). The paper uses both "PGQ" (p.3) and "PEG" (pp.8, 13) for the same reference.

## Claims not supported by the paper's own tables

- "W4A4 achieves a perplexity loss of less than 3" for OPT-175b (Sec. 5.2, p.8): Table 1 gives PT 12.01 -> 15.59, a loss of 3.58.
- "W3A3KV achieves a perplexity loss of less than 1.5" for OPT-175b (Sec. 1, p.3; Sec. 5.2, p.8): Table 1 gives WIKI +1.69 and PT +1.81; only C4 (+1.17) is under 1.5.
- "80%" memory reduction for W3A3KV: OPT-175b at B=64, L=8192 is 2750.1 -> 593.7 GB, i.e. 78.4%; 81.2% at B=1, L=2048 (computed from Table 3).
- Fig. 4 / Fig. 7 captions list cluster counts "(1, 2, 4, 8, and 32)" while the axes include 16.
- Reference [31] for PIQA is a protein-query-algebra paper, i.e. a wrong citation.

## Limitations and open questions

- No full 3-bit activation result; no 2-bit; no LLaMA-family models.
- No latency or real integer-kernel implementation; reorder/LayerNorm fusion is conceptual.
- Calibration sequence length and sampling scheme unspecified; Min-Max statistics with K-means on small per-head point sets appear unstable (R2/R3), and the authors leave this open.
- Why OPT-66b is worst at W4A4 and why OPT-30b collapses at A3KV on zero-shot tasks is unexplained.
- No study of error accumulation across layers, or of interaction between GPTQ weight error and activation quantization error (only combined end-to-end numbers; W16A4 appears only in the cluster ablation).
- Extra precision exemptions (8-bit LayerNorm/softmax outputs) are not ablated.
- K-means initialisation/seed sensitivity is not reported.
