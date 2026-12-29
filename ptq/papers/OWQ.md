# OWQ: Outlier-Aware Weight Quantization for Efficient Fine-Tuning and Inference of Large Language Models

- **Source file:** `ptq/inbox/pdf/OWQ.pdf`, read via page-marked text `ptq/inbox/text/OWQ.txt`
- **Title on page 1:** matches filename (OWQ).
- **Authors (p.1):** Changhun Lee*, Jungyu Jin*, Taesu Kim, Hyungjun Kim, Eunhyeok Park (* equal contribution)
- **Affiliations (p.1):** Dept. of Convergence IT Engineering, POSTECH; Graduate School of AI, POSTECH; SqueezeBits Inc.
- **Venue/date (p.1):** AAAI copyright line "Copyright (c) 2024, Association for the Advancement of Artificial Intelligence"; arXiv:2306.02272v4 [cs.CL], 24 Jan 2024.
- **Code (p.1):** https://github.com/xvyaward/owq

## Read coverage

13 PDF pages total, all 13 read in full from the extracted text: main text pp.1-8, references pp.9-10, Appendix A (proof), B (experiment details), C (additional results), D (calculation details) pp.10-13. Figures 1-5 were read only as extracted text (captions plus bar labels/numbers); Figures 2 and 3 (plots) have no recoverable data in the text. Tables were extracted one cell per line; I re-assembled them by column order. Bar-to-label pairing in Figures 4 and 5 is ambiguous in the extraction (see below).

Terminology: the paper calls GPTQ "OPTQ" throughout (p.1: "OPTQ (Frantar et al. 2023), also known as GPTQ").

## Core problem

Weight-only layer-wise PTQ at 3-4 bits (OPTQ/GPTQ) still degrades, especially for smaller models. Claim: activation outliers concentrated in a few input feature dimensions make the corresponding **weight columns** ("weak columns") disproportionately sensitive, because the layer-wise Hessian $H = 2XX^\top$ has very large entries there (p.3, Fig. 1 left, Fig. 2 p.4). Fix: keep a few whole columns in fp16 (structured mixed precision), quantize the rest with OPTQ plus a truncated (clipped) range. Second contribution: Weak Column Tuning (WCT), a PEFT method that trains only the fp16 weak columns.

## Mathematics

Layer-wise objective (Eq. 3, p.3), $X \in \mathbb{R}^{C_{in}\times N}$, $W \in \mathbb{R}^{C_{out}\times C_{in}}$:

$$\arg\min_{\hat W} E = \arg\min_{\hat W} \lVert WX - \hat W X\rVert_2^2 \quad \text{s.t. } C(\hat W) < C_t$$

Row decomposition (Eq. 8, p.10): $E = \sum_{i=1}^{C_{out}} \lVert W_{i,:}X - \hat W_{i,:}X\rVert_2^2 = \sum_i E_i$. No Hessian interaction between output channels; every row shares the same Hessian (Eq. 4, p.3):

$$H^{(i)} = H = \frac{\partial^2 E_i}{\partial W_{i,:}^2} = 2XX^\top$$

Taylor expansion (Eq. 9, p.10), with $\Delta W_{i,:} = W_{i,:} - \hat W_{i,:}$:

$$E_i = \frac{\partial E_i}{\partial W_{i,:}}\Delta W_{i,:}^\top + \tfrac12 \Delta W_{i,:} H \Delta W_{i,:}^\top$$

Higher-order terms vanish since $E_i$ is quadratic; the paper drops the gradient term by the "trained to a local minimum" argument and writes (Eq. 5 / Eq. 10):

$$E_i \approx \Delta W_{i,:} H \Delta W_{i,:}^\top$$

Reader's remark (not in the paper): the factor $\tfrac12$ of Eq. 9 is silently dropped in Eq. 10, and since $E_i = \Delta W_{i,:} XX^\top \Delta W_{i,:}^\top$ exactly, the relation is exact with $\tfrac12 H$; the "local minimum of the network" argument is not needed for a layer-wise reconstruction loss. Harmless for ranking columns.

Column sensitivity (Eq. 6, p.4), $\lambda_j = H_{jj}$:

$$\text{sensitivity}_j = \lambda_j \lVert \Delta W_{:,j}\rVert_2^2$$

This is the diagonal part of $\sum_i \Delta W_{i,:} H \Delta W_{i,:}^\top = \sum_{j,k} H_{jk}\,\langle \Delta W_{:,j}, \Delta W_{:,k}\rangle$; off-diagonal (cross-column) terms are ignored. Top-$k$ columns by this score are the weak columns. The paper does not specify in the text which quantizer produces $\Delta W$ for the score (presumably the searched round-to-nearest; check the code).

OPTQ/OBC steps reused (Eq. 1-2, p.3):

$$w_q = \arg\min_{w_q} \frac{(\mathrm{quant}(w_q)-w_q)^2}{[H_F^{-1}]_{qq}}, \qquad \delta_F = -\frac{w_q - \mathrm{quant}(w_q)}{[H_F^{-1}]_{qq}}\,(H_F^{-1})_{:,q}$$

Budget to column count (App. D.2, pp.12-13). An OPT block has $12d^2$ weights; let $rd^2$ of them be fp16:

$$t = \frac{w(12d^2 - rd^2) + 16\,rd^2}{12d^2} = w + \frac{16-w}{12}r \;\Rightarrow\; r = \frac{t-w}{16-w}\cdot 12, \qquad k = \mathrm{round}\!\left(\frac{r}{\#\text{layers}}\,d\right)$$

For feed-forward layers $k$ is adjusted so the number of fp16 elements per layer is balanced. Reader's arithmetic check: OPT-6.7B, $d=4096$, $t=3.01$, $w=3$ gives $r\approx 0.00923$, $k=\mathrm{round}(6.3)=6$, i.e. 0.146% of columns, consistent with the paper's "0.15% columns of the key weight matrix" (p.5).

Overhead vs group-wise quantization (Eq. 11-12, p.12): $O_{OWQ} = 12d^2\frac{t-w}{16-w} + 9d$, $O_{group} = \frac{12d^2}{g}$ (LLaMA: $+10.3d$ instead of $+9d$). Stated consequence: 3.01-bit OWQ is roughly g=1024 overhead; 3.1-bit is roughly g=128.

WCT vs QLoRA trainable parameters for a LLaMA block (Eq. 13, p.13): $(5d+2D)k : (11d+3D)r$; with $d=4096$, $D=11008$, $r=64$, $k=8$: 6.8%.

## Algorithm (pseudocode, reconstructed from pp.3-5 and App. D.2)

```
for each transformer block, sequentially from input to output:
  for each linear layer W in block (embedding and head kept full precision):
    H = 2 X X^T                       # same Hessian OPTQ needs, shared
    k = columns allowed by extra-bit budget (uniform per layer in fp16 elements)
    dW = W - quant(W)
    s_j = H_jj * ||dW[:, j]||^2       # Eq. 6
    weak = top-k columns by s_j
    permute weak columns to the END of W          # so OPTQ compensation flows into them
    (step, zero_point) = 2D grid search minimising ||W - RTN_trunc(W)|| on non-weak cols
    run OPTQ column by column on non-weak columns with the searched range;
        error-compensation updates (Eq. 2) also land on the fp16 weak columns
    store: low-bit matrix with weak columns zero-filled, fp16 weak columns, one int index per weak column
WCT (optional): freeze low-bit matrix, fine-tune only the fp16 weak columns per task
```

Inference kernel (p.6): decompress low-bit matrix to fp16 and run dense GeMV (same as OPTQ kernel), plus a second GeMV on the gathered input channels of the weak columns.

## Calibration setup

- Identical to OPTQ: **128 random segments of 2048 tokens from C4** (p.5). C4 perplexity is therefore not fully zero-shot (p.11).
- 3 seeds, results reported with error margin (p.5).
- **No calibration-sensitivity study**: no sweep over number of samples, sequence length or calibration dataset. The only related evidence is seed variance in the tables, which is small for WikiText-2/C4 but large in places on PTB (LLaMA-65B 4.01-bit PTB 9.56 +/- 1.86, 3.1-bit 9.87 +/- .87, Table 11 p.11).
- Evaluation (App. B.1, p.10): WikiText-2 validation joined with two newlines; PTB and C4 joined with a space; default HF tokenizer. lm-evaluation-harness for few-shot tasks.
- Hardware: single A100 80GB or RTX3090 24GB; PyTorch 2.0 (p.5).

## Empirical numbers

Baseline OPTQ rows use true-sequential + act-order (TS+AO); OWQ rows do not unless stated (p.5, p.11). "*" = 0.05 extra bits used instead of 0.01 for OPT-125M/350M because 0.01 bits yields few or no weak columns (Table 1 caption).

**Table 1 (p.6), OPT WikiText-2 perplexity**

| Method | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 27.65 | 22.00 | 14.63 | 12.47 | 10.86 | 10.13 | 9.56 | 9.34 |
| RTN | 4 | 37.28 | 25.94 | 48.17 | 16.92 | 12.10 | 11.32 | 10.98 | 110 |
| OPTQ | 4 | 32.05 | 23.87 | 15.47 | 12.83 | 11.14 | 10.29 | 9.57 | 9.34 |
| OWQ | 4.01 | 29.47* | 23.19* | 15.01 | 12.39 | 10.87 | 10.26 | 9.50 | 9.25 |
| OPTQ | 3 | 53.43 | 32.28 | 20.90 | 16.55 | 12.88 | 11.58 | 10.29 | 9.90 |
| OWQ | 3.01 | 35.26* | 26.59* | 16.40 | 13.21 | 11.21 | 11.48 | 9.61 | 9.28 |
| OWQ+TS+AO | 3.01 | 35.19* | 25.86* | 15.96 | 13.28 | 11.20 | 11.14 | 9.66 | 9.31 |
| OWQ | 3.1 | 33.41 | 26.00 | 15.39 | 12.98 | 11.14 | 10.38 | 9.57 | 9.30 |

(Std devs omitted here; all between .01 and .68, see Table 1.)

**Table 2 (p.6), LLaMA WikiText-2 perplexity**

| Method | Bits | 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|
| full | 16 | 5.68 | 5.09 | 4.10 | 3.53 |
| RTN | 4 | 6.29 | 5.53 | 4.54 | 3.92 |
| OPTQ | 4 | 6.10 | 5.36 | 4.45 | 4.10 |
| OWQ | 4.01 | 5.94 | 5.25 | 4.25 | 3.74 |
| OPTQ | 3 | 8.13 | 6.67 | 5.67 | 5.41 |
| OWQ | 3.01 | 6.66 | 5.66 | 4.75 | 4.25 |
| OWQ | 3.1 | 6.41 | 5.56 | 4.63 | 4.09 |

**Table 3 (p.7), OPT average of ARC-challenge (25-shot), Hellaswag (10-shot), MMLU (5-shot), %**

| Method | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 26.78 | 28.77 | 36.34 | 40.27 | 44.22 | 45.34 | 47.97 | 49.86 |
| OWQ | 4.01 | 26.67* | 28.85* | 36.48 | 39.75 | 43.94 | 45.42 | 47.83 | 49.57 |
| OPTQ | 4 | 26.43 | 28.31 | 36.41 | 39.66 | 43.69 | 44.97 | 47.58 | 49.47 |
| OWQ | 3.1 | 25.99 | 27.77 | 35.86 | 38.93 | 42.80 | 44.50 | 47.20 | 49.02 |
| OWQ | 3.01 | 26.18* | 27.91* | 35.51 | 38.79 | 42.51 | 44.62 | 47.17 | 48.84 |
| OPTQ | 3 | 26.00 | 27.78 | 34.01 | 37.16 | 41.63 | 43.70 | 46.65 | 48.01 |

**Table 4 (p.7), LLaMA same three-task average, %**

| Method | Bits | 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|
| full | 16 | 54.81 | 61.56 | 68.21 | 71.17 |
| OWQ | 4.01 | 54.01 | 60.54 | 68.12 | 70.30 |
| OPTQ | 4 | 52.91 | 59.90 | 66.96 | 69.92 |
| OWQ | 3.1 | 51.93 | 58.84 | 66.18 | 69.26 |
| OWQ | 3.01 | 50.21 | 57.69 | 66.21 | 68.82 |
| OPTQ | 3 | 47.06 | 52.87 | 61.15 | 65.75 |

**Table 5 (p.7), kernel latency overhead of OWQ 3.01-bit vs OPTQ 3-bit kernel, %**

| Layer | OPT-6.7B | OPT-13B | OPT-66B | Layer | LLaMA-7B | 13B | 65B |
|---|---|---|---|---|---|---|---|
| k/q/v/o | 3.07 | 3.11 | 2.84 | k/q/v/o | 3.21 | 3.47 | 2.34 |
| fc1 | 2.31 | 1.53 | 1.65 | up/gate | 2.34 | 2.01 | 1.65 |
| fc2 | 2.15 | 2.04 | 2.23 | down | 2.03 | 2.21 | 2.03 |

**Table 6 (p.8), group-wise quantization**

| Method / bits / group | OPT-6.7B Wiki2 | PTB | C4 | lambada (up) | LLaMA-7B Wiki2 | PTB | C4 | winogrande (up) |
|---|---|---|---|---|---|---|---|---|
| OPTQ 3 | 12.76 | 19.35 | 14.55 | 60.15 | 8.08 | 14.13 | 10.26 | 64.33 |
| OPTQ 3 g1024 | 12.05 | 18.01 | 13.89 | 64.44 | 7.15 | 12.75 | 9.12 | 66.26 |
| OPTQ 3 g128 | 11.55 | 17.26 | 13.43 | 64.96 | 6.56 | 12.48 | 8.36 | 67.60 |
| OWQ 3.01 | 11.22 | 16.32 | 13.23 | 69.94 | 6.65 | 12.47 | 8.62 | 67.05 |
| OWQ 3.01 g1024 | 11.18 | 16.32 | 13.19 | 68.91 | 6.61 | 12.05 | 8.49 | 67.60 |
| OWQ 3.01 g128 | 11.16 | 16.23 | 13.10 | 68.61 | 6.40 | 11.72 | 8.18 | 69.57 |

**Table 7 (p.8), weak-column selection metric, WikiText-2 ppl** (caption says "LLaMA" but rows are OPT-6.7B and LLaMA-7B; bit-width not stated in caption, values match the 3.01-bit setting)

| Model | $\lambda_j\lVert\Delta W_{:,j}\rVert^2$ | $\lambda_j$ only | $\lVert\Delta W_{:,j}\rVert^2$ only | $\sum\lvert W_{:,j}\rvert$ |
|---|---|---|---|---|
| OPT-6.7B | 11.23 | 11.25 | 13.08 | 14.77 |
| LLaMA 7B | 6.64 | 6.76 | 11.57 | 10.12 |

**Table 8 (p.8), effective-bit sweep, OPT-6.7B, overheads vs OPTQ 3-bit**

| Eff. bit | 3.005 | 3.01 | 3.05 | 3.10 | 3.20 | 3.30 |
|---|---|---|---|---|---|---|
| Wiki-2 ppl | 11.38 | 11.22 | 11.19 | 11.17 | 11.15 | 11.13 |
| Latency % | 2.89 | 2.91 | 4.19 | 6.21 | 6.86 | 8.69 |
| Memory % | 0.21 | 0.41 | 2.04 | 3.95 | 7.60 | 10.95 |

**Truncation ablation (text, p.5, OPT-6.7B WikiText-2):** range search lowers OWQ from 12.14 to 11.21; applying the same truncation to plain OPTQ raises ppl from 12.88 to 48.26. Explanation given: weak columns in key/query layers have exceptionally large values and truncating them is catastrophic; OWQ keeps them in fp16.

**Storage (p.5):** 3.01-bit OPT-175B needs about 260 MB more than 3-bit OPTQ (about 63.1 GB). Additional storage overhead "negligible (about 0.3%)" (p.4).

**Appendix Table 9 (p.11), OPT PTB ppl**

| Method | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 38.99 | 31.08 | 20.29 | 17.97 | 15.77 | 14.52 | 14.04 | 13.36 |
| RTN | 4 | 53.89 | 36.79 | 57.30 | 31.05 | 18.84 | 16.51 | 15.40 | 225.66 |
| OPTQ | 4 | 45.66 | 33.35 | 21.60 | 18.95 | 16.32 | 14.83 | 14.21 | 13.52 |
| OWQ | 4.01 | 41.76* | 32.36* | 21.39 | 18.34 | 15.82 | 14.77 | 14.13 | 13.42 |
| OPTQ | 3 | 133.78 | 44.36 | 30.61 | 24.95 | 19.21 | 16.40 | 15.11 | 14.33 |
| OWQ | 3.01 | 49.29* | 38.22* | 23.64 | 19.88 | 16.33 | 17.00 | 14.36 | 13.67 |
| OWQ | 3.1 | 46.84 | 37.36 | 22.30 | 19.33 | 16.28 | 14.99 | 14.33 | 13.60 |

**Appendix Table 10 (p.11), OPT C4 ppl**

| Method | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 26.56 | 22.59 | 16.07 | 14.34 | 12.71 | 12.06 | 11.44 | 10.99 |
| RTN | 4 | 33.91 | 26.21 | 24.51 | 18.43 | 14.36 | 13.36 | 13.46 | 309. |
| OPTQ | 4 | 29.42 | 24.14 | 16.73 | 14.85 | 12.99 | 12.24 | 11.56 | 11.08 |
| OWQ | 4.01 | 27.93* | 23.37* | 16.49 | 14.60 | 12.83 | 12.17 | 11.49 | 11.02 |
| OPTQ | 3 | 42.64 | 29.90 | 20.46 | 17.48 | 14.56 | 13.16 | 12.14 | 11.53 |
| OWQ | 3.01 | 31.28* | 26.40* | 17.69 | 15.36 | 13.23 | 13.29 | 11.69 | 11.17 |
| OWQ | 3.1 | 30.01 | 25.95 | 17.14 | 15.16 | 13.17 | 12.42 | 11.67 | 11.16 |

**Appendix Table 11 (p.11), LLaMA PTB ppl**

| Method | Bits | 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|
| full | 16 | 10.12 | 9.08 | 8.16 | 8.88 |
| RTN | 4 | 11.25 | 9.78 | 8.65 | 10.66 |
| OPTQ | 4 | 11.37 | 9.49 | 8.43 | 9.84 |
| OWQ | 4.01 | 10.67 +/- .17 | 9.30 +/- .04 | 8.29 +/- .01 | 9.56 +/- 1.86 |
| OPTQ | 3 | 15.05 | 11.67 | 9.92 | 10.37 |
| OWQ | 3.01 | 12.46 +/- .50 | 10.02 +/- .04 | 8.69 +/- .01 | 8.33 +/- .06 |
| OWQ | 3.1 | 11.14 +/- .08 | 9.73 +/- .06 | 8.62 +/- .02 | 9.87 +/- .87 |

**Appendix Table 12 (p.11), LLaMA C4 ppl**

| Method | Bits | 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|
| full | 16 | 7.34 | 6.80 | 6.13 | 5.98 |
| RTN | 4 | 8.12 | 7.23 | 6.54 | 6.45 |
| OPTQ | 4 | 7.77 | 7.07 | 6.39 | 6.31 |
| OWQ | 4.01 | 7.67 | 6.97 | 6.25 | 6.21 +/- .22 |
| OPTQ | 3 | 10.26 | 8.70 | 7.82 | 7.28 |
| OWQ | 3.01 | 8.62 | 7.43 | 6.74 | 6.31 |
| OWQ | 3.1 | 8.16 | 7.31 | 6.57 | 6.48 +/- .05 |

**Appendix Table 13 (p.12), which layers get weak columns, OPT-6.7B WikiText-2 ppl, fixed capacity budget** (bit-width not stated in the caption)

| Layers with OWQ | ppl |
|---|---|
| Wk, Wq | 11.26 |
| Wk, Wv | 19.87 |
| Wk, Wfc1 | 22.25 |
| Wq, Wv | 111.57 |
| Wv, Wfc1 | 89.92 |
| Wk, Wq, Wv | 11.31 |
| Wk, Wq, Wfc1 | 11.24 |
| Wk, Wq, Wout | 11.26 |
| Wq, Wv, Wout | 111.81 |

**WCT fine-tuning (Fig. 4, p.7; LLaMA-7B, 4-bit, OpenAssistant subset, 80 Vicuna questions x 2 orderings = 160 GPT-4 judgements, nucleus p=0.9, T=0.7; LoRA and QLoRA rank 64).** Extracted bar values, in order, (WCT won / tied / lost): 68/26/66, 146/10/4, 71/25/64, 78/29/53, 72/30/58, 81/25/54. Each triple sums to 160. Only the last pairing is confirmed by the text: WCT r=64 vs QLoRA, 81 vs 54 (p.7). The other bar-to-opponent pairings (base model "*", LoRA, QLoRA; WCT r=8, 8, 8, 16, 32) are **not recoverable from the extraction**; 146/10/4 is very likely WCT r=8 vs the un-tuned base model, but that is my inference. Text claims: r=8 uses 6.8% of QLoRA's learnable parameters, outperforms QLoRA and is comparable to fp LoRA; OWQ+WCT matches fp LoRA at 24.4% of memory during inference.

**PTQ method inside WCT (Fig. 5, p.8; r=8, asymmetric per-channel linear quantization).** Extracted (left won / tied / right won): 76/31/53, 74/28/58, 71/25/64, 64/27/69, 68/31/61; each sums to 160. Labels: left = WCT w/ OWQ (x3), WCT w/ minmax OPTQ, WCT w/ minmax RTN; right = QLoRA (x3), WCT w/ minmax RTN, WCT w/ minmax OPTQ. Pairing ambiguous in extraction. Conclusion stated: pre-fine-tuning quantization quality carries through to post-fine-tuning quality.

## 2 / 3 / 4-bit behaviour

- **No 2-bit results anywhere in the paper.** Only 3, 3.005-3.3, and 4/4.01 bits.
- **3-bit:** this is where OWQ matters. OPT-125M Wiki2 53.43 -> 35.26 (0.05 extra bits); OPT-6.7B 12.88 -> 11.21; LLaMA-7B 8.13 -> 6.66; LLaMA-65B 5.41 -> 4.25 (Tables 1-2). Few-shot average for LLaMA-7B 47.06 -> 50.21, LLaMA-13B 52.87 -> 57.69 (Table 4). 3.1-bit OWQ is roughly at 4-bit OPTQ: OPT-6.7B 11.14 vs 11.14; LLaMA-65B 4.09 vs 4.10; but LLaMA-7B 6.41 vs 6.10 and LLaMA-13B 5.56 vs 5.36, so "comparable" is looser for LLaMA (Table 2).
- **4-bit:** gains are small but consistent: OPT-6.7B 11.14 -> 10.87 (full 10.86); LLaMA-7B 6.10 -> 5.94; LLaMA-65B 4.10 -> 3.74 (full 3.53). 0.01 extra bit is said to be sufficient at 4 bits (p.5).
- **Saturation (Table 8):** nearly all gain is at 3.005-3.01 bits (11.38, 11.22); 3.3 bits only reaches 11.13 at 10.95% memory and 8.69% latency overhead.
- Baseline oddity: 4-bit OPTQ (TS+AO) is **worse than RTN** on LLaMA-65B WikiText-2 (4.10 vs 3.92, Table 2) and on LLaMA-7B PTB (11.37 vs 11.25, Table 11). The paper does not comment.

## Cross-layer / cross-block error interaction

- Quantization is sequential layer-wise from input to output (p.3), inheriting OPTQ's scheme; no block-wise or end-to-end reconstruction and no explicit model of error propagation.
- The only direct statement: the OPTQ "true-sequential" option accounts for quantization error from previous layers within a block; its benefit "is also mitigated as quantization error is already greatly reduced by using OWQ" (p.6). Evidence: OWQ vs OWQ+TS+AO at 3.01 bits in Table 1 is mixed (helps at 350M 26.59 -> 25.86, 1.3B 16.40 -> 15.96, 13B 11.48 -> 11.14; slightly hurts at 2.7B, 30B, 66B).
- Act-order is interpreted as a weaker form of sensitivity-aware ordering (p.6).
- **Cross-layer coupling within attention (Table 13, p.12):** weak columns must be kept in *both* key and query; Wq+Wv without Wk gives 111.57, Wk+Wv gives 19.87, Wk+Wq gives 11.26. Attributed to the range-search (truncation) stage being sensitive to large-magnitude weak columns in k/q. This is the strongest inter-layer finding in the paper and is appendix-only.
- Within-layer: permuting weak columns to the end lets OPTQ's compensation updates from all quantized columns accumulate in fp16 columns (p.4), i.e. the fp16 columns act as an error sink.
- Sensitivity metric ignores off-diagonal Hessian terms (cross-column interaction).

## Compute cost

- Shares the Hessian with OPTQ, so overhead is the column selection and the 2D grid search. OPT-66B quantized in under 3 hours on one A100 (p.7). No table of quantization times; no direct OPTQ timing comparison given.
- Inference latency overhead at 3.01 bits: up to 3.21% (LLaMA-7B k/q/v/o), Table 5. Memory overhead 0.41% at 3.01, 3.95% at 3.1 (Table 8).

## Hidden assumptions and implementation tricks

- Effective bit-widths are computed with the **storage-favoured** layout (weak columns removed from the low-bit matrix) while the actual kernel uses the **latency-favoured** zero-filled layout; with zero-fill, 3.01 becomes 3.012 bits (App. B.2, pp.10-11).
- Small models (OPT-125M/350M) use 0.05 extra bits, not 0.01, in the rows labelled 3.01/4.01 (Table 1, 3, 9, 10 captions).
- OPTQ baselines use TS+AO; OWQ does not (p.5, p.11).
- Extra-bit budget is distributed evenly across the linear layers of a block (p.5); per-layer rate tuning called "prohibitively expensive" (p.12).
- Embedding and head stay full precision (p.3).
- Range search minimises weight-space RTN error with truncation, then OPTQ is run on top (p.5); it is not an output-error search.
- Fig. 3 (p.4): selected weak columns are not the large-magnitude columns in general; selection differs from magnitude-based outlier methods.
- Table 6's OPTQ 3-bit baselines (12.76 OPT-6.7B, 8.08 LLaMA-7B Wiki2) differ slightly from Table 1/2 (12.88, 8.13); not explained (likely different run/seed).

## Findings buried in appendices

- Key/query coupling (Table 13) above.
- PTB on LLaMA-65B is unstable: fp16 65B (8.88) is worse than fp16 30B (8.16); OWQ 3.01-bit (8.33) beats fp16; 4.01-bit has std 1.86 (Table 11). PTB numbers for this model should not be used as evidence.
- **OPT-13B anomaly:** OWQ 3.01 barely helps on Wiki2 (11.48 vs OPTQ 11.58) and is *worse* than 3-bit OPTQ on PTB (17.00 vs 16.40, Table 9) and C4 (13.29 vs 13.16, Table 10). 3.1 bits fixes it (10.38 / 14.99 / 12.42). The paper does not discuss this.
- LLaMA-65B C4: OWQ 3.1 (6.48) is worse than OWQ 3.01 (6.31) (Table 12).
- C4 perplexity is not zero-shot because calibration is from C4 train (p.11).

## Contradictions with other work stated by the paper

- Dettmers et al. 2022 report activation outliers in models above 6.7B parameters; OWQ finds weak-column treatment helps well below that size (p.6).
- Clipping/truncation, widely reported as beneficial for quantization, is catastrophic when applied to plain OPTQ on LLMs (12.88 -> 48.26) unless weak columns are excluded (p.5).
- Prior "outlier-aware" quantization (Park et al. 2018) selects by weight magnitude to minimise weight error; OWQ argues output-error sensitivity selects different columns (p.4, Fig. 3), supported by Table 7 where magnitude-style metrics do much worse.
- Group-wise quantization in OPTQ is claimed to be dominated by OWQ: 3.01-bit OWQ has about 10% of the g128 overhead with comparable or better results (p.8, Table 6). Note LLaMA-7B Wiki2 OPTQ g128 6.56 vs OWQ 3.01 6.65, and C4 8.36 vs 8.62, so on LLaMA-7B perplexity g128 is slightly better.

## Limitations and open questions

- No 2-bit experiments; no calibration-size/dataset/sequence-length ablation.
- Uniform per-layer budget; layer-wise allocation left as future work (p.12).
- Diagonal-only sensitivity; no analysis of how many weak columns coincide with known outlier dimensions across layers or whether they are shared between layers/blocks.
- No theoretical account of TS/AO (acknowledged, p.6).
- The 13B failure case at 3.01 bits and the unstable 65B PTB numbers are unexplained.
- GPT-4 pairwise judging for WCT has an acknowledged order bias (mitigated by evaluating both orders, p.7); no automatic metrics for WCT.
- Not explained in text: which quantizer defines $\Delta W$ in Eq. 6, and the exact grid of the 2D search.
