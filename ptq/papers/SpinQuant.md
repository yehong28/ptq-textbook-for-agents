# SpinQuant: LLM Quantization with Learned Rotations

- **PDF**: `ptq/inbox/pdf/SpinQuant.pdf` (title on p.1 matches filename)
- **Authors (p.1)**: Zechun Liu*, Changsheng Zhao*, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, Tijmen Blankevoort (* equal contribution)
- **Affiliation**: Meta
- **Venue / date / id**: "Published as a conference paper at ICLR 2025"; arXiv:2405.16406v4 [cs.LG], 20 Feb 2025
- **Code**: github.com/facebookresearch/SpinQuant (p.1)

## Read coverage

- 24 pages total, all 24 read from pypdf text extraction (no page-marked .txt was in inbox/text).
- Main text pp.1-10, references pp.11-13, Appendix A.1-A.10 (pp.14-18, tables to p.20), Appendix B (pp.18-19), Appendix C (p.20), Figures 8-11 (pp.21-24).
- Figures are images: I read captions only. Figures 2, 3, 4, 6, 7, 8-11 were not visually inspected, so any numbers below about figures come from captions or body text.
- Extraction quality: tables are readable but some rows are concatenated on one line. Equations 1, 3, 4, 5 are flattened; I reconstructed them and say so where it matters.

## Core problem

Outliers in weights and activations stretch the quantization range, so few effective bits remain for typical values (p.1, Sec. 2 p.3). Random rotations (QuaRot, QuIP#) remove outliers, but the paper shows the quantized accuracy depends heavily on which random rotation is drawn:

- 100 random trials, LLaMA-2 7B, W4A4: best random rotation beats worst by 13 points zero-shot average; random Hadamard still varies by as much as 6 points (Sec. 2.2 p.4, Figure 4 p.4).
- Proposal: learn the rotations on the Stiefel manifold against the end-to-end task loss of the quantized network, weights frozen.

## Mathematics

### Quantizer (Eq. 1, p.3; reconstructed from flattened text)

$$X_Q = \alpha \left\lfloor \frac{X_R - \beta}{\alpha} \right\rceil + \beta$$

- Symmetric: $\alpha = \max(|X_R|)/(2^{N-1}-1)$, $\beta = 0$.
- Asymmetric: $\alpha = (\max(X_R) - \min(X_R))/(2^N - 1)$, $\beta = \min(X_R)$.

### Rotation parameterization (Sec. 3.1, pp.4-5; Figure 1 p.2, Figure 5 p.5)

Four rotations:

| Rotation | Where | Shape | Mergeable | Learned |
|---|---|---|---|---|
| $R_1$ | residual stream, one global matrix | $(D_{token}, D_{token})$ | yes | yes |
| $R_2$ | between $W_v$ and $W_o$, head-wise, per layer | $(D_{head}, D_{head})$ | yes | yes |
| $R_3$ | on queries/keys (KV cache) | Hadamard | no (online) | no |
| $R_4$ | input of MLP down-projection | Hadamard | no (online) | no |

Invariance of $R_1$: embedding output becomes $XR_1$; every layer reading from the residual multiplies by $R_1^{-1} = R_1^\top$ first, every layer writing to it multiplies by $R_1$. For a linear reader $W$ (row-vector convention as in Figure 1):

$$ (X R_1)(R_1^{-1} W) = X W $$

So Figure 1(b),(c) merges: $W_q, W_k, W_v, W_{up}, W_{gate} \to W R_1^{-1}$ on the input side; $W_o, W_{down} \to R_1$ on the output side. Requires RMSNorm scale $\alpha$ to be folded into the following weight so the norm commutes with rotation (footnote 2, p.5, citing SliceGPT).

Invariance of $R_2$: $W_v$ output is rotated by $R_2$, $W_o$ input by $R_2^\top$, head-wise; there is no operator between them, so they cancel (Figure 5 p.5). Improves value-cache and out-projection-input quantization.

Variants:
- **SpinQuant_no_had**: only $R_1, R_2$; weights are replaced, forward pass unchanged.
- **SpinQuant_had**: adds online Hadamard $R_3, R_4$ (two per block, vs four per block in QuaRot, Sec. 4.3.4 p.8).

### Objective (Eq. 2, p.5)

$$\arg\min_{R \in \mathcal{M}} \; \mathcal{L}_Q(R_1, R_2 \mid W, X)$$

$\mathcal{M}$ is the Stiefel manifold, $\mathcal{L}_Q$ is the task loss (cross-entropy) of the quantized network on the calibration set. This is an end-to-end loss, not a layer-wise or block-wise reconstruction loss.

### Cayley SGD (Eq. 3-4, pp.5-6)

$$R' = \Delta R(Y) R := \left(I - \tfrac{\alpha}{2} Y\right)^{-1}\left(I + \tfrac{\alpha}{2} Y\right) R$$

$$Y = \hat G - \hat G^\top, \qquad \hat G := G R^\top - \tfrac12 R R^\top G R^\top, \qquad G := \nabla_R \mathcal{L}_Q$$

Why $R'$ stays orthonormal (paper asserts; derivation mine): let $A = \tfrac{\alpha}{2}Y$, $A^\top = -A$. Then

$$\Delta R^\top \Delta R = (I + A)^\top (I - A)^{-\top}(I - A)^{-1}(I + A) = (I - A)(I + A)^{-1}(I - A)^{-1}(I + A) = I$$

since $(I-A)$ and $(I+A)^{-1}$ commute. Hence $R'^\top R' = R^\top R = I$.

The inverse is avoided by a fixed-point iteration (Li et al., 2020); cost is about 2x a naive SGD step per iteration (p.6). $\{R_1, R_2\}$ are about 0.26% of the weight size (p.6).

### Why a rotation-invariant network has a non-zero gradient in R (Appendix B.1, Eq. 5, p.18)

For one linear layer with rotated, quantized weight and activation:

$$\frac{\partial \sum_{ij} \big(Q(W R^{-1})\, Q(R X)\big)_{ij}}{\partial R_{mn}} = \sum_{ij} -(W R^{-1})_{im}\,(R^{-1} Q(RX))_{nj} + Q(W R^{-1})_{im}\, X_{nj}$$

Derivation (mine; assumes a straight-through estimator $\partial Q(A)/\partial A = I$, which the paper does not state explicitly): $d(WR^{-1}) = -WR^{-1}\,dR\,R^{-1}$ and $d(RX) = dR\,X$, so

$$df = \sum_{ij}\big[-W R^{-1}\, dR\, R^{-1} Q(RX) + Q(WR^{-1})\, dR\, X\big]_{ij}$$

Reading off the coefficient of $dR_{mn}$ gives Eq. 5. Without $Q$ the two terms are $-(WR^{-1})_{im}X_{nj} + (WR^{-1})_{im}X_{nj} = 0$. The paper's three conclusions (p.19): non-zero in general; zero without quantization; driven by (1) quantized vs unquantized rotated weights and (2) quantized vs unquantized rotated activations.

### Kurtosis evidence (Sec. 2.1 p.3, Figure 3 p.3)

Activation kurtosis exceeds 200 in many layers before rotation and is approximately 3 in all layers after a random rotation. Measured on the five layers reading from the residual (Q/K/V/Up/Gate) of each block of LLaMA-2 7B.

## Algorithm (pseudocode, assembled from Sec. 3, 4.1, 4.3.2)

```
Input: pretrained LLM (pre-norm), calibration set (800 WikiText-2 samples)
1. Fold RMSNorm scales into following weights            # footnote 2, p.5
2. Init R1 (D_token x D_token) and per-layer R2 (D_head x D_head)
   as random Hadamard matrices                           # Sec. 4.1
3. If SpinQuant_had: insert fixed online Hadamard R3 (KV) and R4 (MLP down-proj input)
4. Build the rotated network with activation (and KV) quantizers ON,
   weights kept 16-bit                                   # "Cayley on 16-4-KV", Sec. 4.3.2
5. For t in 1..100:                                      # lr 1.5 linearly decayed to 0
     G  = grad of cross-entropy wrt R (weights frozen)
     Gh = G R^T - 0.5 R R^T G R^T
     Y  = Gh - Gh^T
     R  = (I - a/2 Y)^{-1} (I + a/2 Y) R                 # fixed-point iteration, no inverse
6. Merge R1, R2 into the weights
7. Quantize rotated weights with GPTQ
   (128 WikiText-2 samples, seq len 2048) or RTN
Output: quantized model; no_had needs no forward-pass change
```

## Calibration setup

- **Rotation learning**: 800 samples from WikiText-2, 100 iterations, lr 1.5 linearly decayed to 0 (Sec. 4.1 p.6). Sequence length and batch size for these 800 samples are not stated in the PDF.
- **GPTQ stage**: 128 samples from WikiText-2, sequence length 2048 (Sec. 4.1 p.6).
- **Evaluation**: WikiText-2 test perplexity plus 8 zero-shot tasks (BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA). Note the perplexity metric is in-domain to the calibration data.
- **Activation / KV quantizer**: asymmetric min-max, no clipping (Appendix A.4 p.14).

### Calibration-sensitivity evidence

1. **Sample count and iterations** (Table 11, p.17; LLaMA-2 7B, 4-4-4, Wiki ppl only):

| | 128 samples | 800 samples | 10 it | 25 it | 50 it | 100 it | 200 it |
|---|---|---|---|---|---|---|---|
| Wiki ppl | 6.2 ±0.03 | 6.2 ±0.03 | 6.6 ±0.02 | 6.4 ±0.02 | 6.3 ±0.03 | 6.2 ±0.03 | 6.2 ±0.05 |

   The 6.2 values match the RTN column of Table 4, so this ablation appears to be RTN, not GPTQ (my inference). No zero-shot numbers, no sample counts below 128.

2. **Dataset** (Table 13, p.18; LLaMA-2 7B, rotation calibration data swapped to C4):

| Calib | Bits | 0-shot Avg | Wiki2 ppl |
|---|---|---|---|
| Wiki2 | 4-4-16 | 64.1 | 5.9 |
| Wiki2 | 4-4-4 | 64.0 | 5.9 |
| C4 | 4-4-16 | 64.3 | 5.9 |
| C4 | 4-4-4 | 64.3 | 6 |

   Only one model, only 4-bit, only two datasets. The text says C4 was used for rotation optimization; whether GPTQ calibration was also switched is not stated.

3. **Seed variance** (Table 4, p.9; LLaMA-2 7B, RTN):

| Bits | Metric | No Cayley, FP rot | No Cayley, Hadamard | Cayley, FP init | Cayley, Hadamard init |
|---|---|---|---|---|---|
| 4-16-16 | 0-shot | 62.5 ±0.8 | 62.4 ±1.0 | 64.9 ±0.4 | 64.6 ±0.3 |
| 4-16-16 | Wiki | 6.7 ±0.12 | 6.9 ±0.45 | 5.5 ±0.01 | 5.5 ±0.01 |
| 4-4-16 | 0-shot | 49.4 ±2.8 | 59.0 ±1.0 | 61.6 ±0.4 | 61.8 ±0.4 |
| 4-4-16 | Wiki | 15.9 ±4.04 | 8.2 ±0.73 | 6.2 ±0.06 | 6.1 ±0.03 |
| 4-4-4 | 0-shot | 48.3 ±2.7 | 58.7 ±1.0 | 61.5 ±0.8 | 61.5 ±0.3 |
| 4-4-4 | Wiki | 18.2 ±4.35 | 8.2 ±0.36 | 6.3 ±0.08 | 6.2 ±0.03 |

   Number of seeds behind the ± values is not stated for this table.

## Empirical numbers

### Table 1 (p.7): 0-shot8 average / Wiki ppl, SpinQuant uses GPTQ

Full precision: LLaMA-2 7B 66.9/5.5, 13B 68.3/5.0, 70B 72.9/3.3, LLaMA-3.2 1B 56.9/13.4, 3.2 3B 63.9/10.7, LLaMA-3 8B 69.6/6.1, Mistral-7B 71.0/5.4.

| Bits (W-A-KV) | Method | L2-7B | L2-13B | L2-70B | L3.2-1B | L3.2-3B | L3-8B | Mistral-7B |
|---|---|---|---|---|---|---|---|---|
| 4-8-16 | RTN | 62.4/7.9 | 57.3/6.7 | 68.6/5.0 | 55.4/20.7 | 58.6/29.0 | 65.5/8.2 | 59.3/6.8 |
| 4-8-16 | GPTQ | 64.9/20.2 | 65.2/5.9 | 71.7/4.3 | 55.0/17.3 | 58.7/25.2 | 64.5/7.2 | 51.7/8.6 |
| 4-8-16 | SpinQuant_no_had | 65.7/5.8 | 68.2/5.1 | 72.1/3.7 | 56.0/15.3 | 61.4/11.6 | 68.6/6.7 | 68.8/5.7 |
| 4-8-16 | SpinQuant_had | 65.7/5.7 | 68.1/5.0 | 72.7/3.5 | 56.5/14.4 | 63.2/11.5 | 68.4/6.5 | 69.9/5.5 |
| 4-8-8 | SpinQuant_no_had | 65.8/5.8 | 68.1/5.1 | 72.2/3.7 | 55.7/15.3 | 61.8/11.7 | 68.6/6.7 | 69.4/5.7 |
| 4-8-8 | SpinQuant_had | 65.8/5.7 | 68.2/5.1 | 72.7/3.5 | 55.8/14.3 | 63.2/11.2 | 68.8/6.5 | 70.2/5.5 |
| 4-4-16 | RTN | 35.6/2e3 | 35.3/7e3 | 35.1/2e5 | 41.2/1e2 | 42.1/7e2 | 43.9/2e2 | 41.4/4e2 |
| 4-4-16 | GPTQ | 36.8/9e3 | 35.2/5e3 | 35.5/2e6 | 41.6/1e2 | 43.4/3e2 | 40.6/2e2 | 40.4/3e2 |
| 4-4-16 | LLM-QAT | 47.8/12.9 | 34.3/4e3 | – | 42.0/62.1 | 46.9/37.6 | 44.9/42.9 | – |
| 4-4-16 | SpinQuant_no_had | 57.0/9.2 | 61.8/7.2 | 61.0/7.3 | 44.8/48.4 | 52.9/22.4 | 51.9/18.6 | 52.7/13.4 |
| 4-4-16 | SpinQuant_had | 64.1/5.9 | 67.2/5.2 | 71.0/3.8 | 53.5/15.3 | 61.0/11.1 | 65.8/7.1 | 68.4/5.7 |
| 4-4-4 | SmoothQuant | 39.0/7e2 | 40.5/56.6 | 55.9/10.5 | 36.5/2e3 | 40.0/6e2 | 38.7/2e3 | – |
| 4-4-4 | LLM-QAT | 44.9/14.9 | 35.0/4e3 | – | 41.5/76.2 | 45.9/42.0 | 43.2/52.5 | – |
| 4-4-4 | SpinQuant_no_had | 56.0/9.2 | 60.7/7.1 | 62.0/7.4 | 45.3/47.7 | 52.9/22.4 | 52.6/18.6 | 52.4/13.7 |
| 4-4-4 | SpinQuant_had | 64.0/5.9 | 66.9/5.3 | 71.2/3.8 | 53.4/15.9 | 60.5/11.4 | 65.5/7.3 | 68.6/5.8 |

Weight-only baselines quoted at 4-8-16 (Wiki ppl only, Table 1 p.7): AWQ (w4) 6.2 / 5.1 (7B/13B); OmniQuant (w4) 5.7 / 5.0 / 3.5; QuIP# (w4) 5.6 / 5.0 / 3.4 (7B/13B/70B). Rows not reproduced here (SmoothQuant and LLM-QAT at A8, RTN/GPTQ at 4-8-8 and 4-4-4) are in Table 1 and in full per-task form in Tables 7-9 (pp.15-17).

Headline claims in Sec. 4.2 (p.7), all checked against Table 1:
- 4-4-4 LLaMA-2 7B/13B/70B, SpinQuant_had gap to FP: 2.9 / 1.4 / 1.7 points.
- SpinQuant_no_had at 4-4-4: +11.1 over LLM-QAT on 7B, +20.2 over SmoothQuant on 13B; gap to FP 10.9 / 7.6.
- Mistral-7B 4-8-8: no_had +10.5 over RTN (69.4 vs 58.9).

### Table 2 (p.8): learned vs random Hadamard, 0-shot8 average

| | L3.2-3B 4-4-16 | 4-4-4 | L3-8B 4-4-16 | 4-4-4 | Mistral 4-4-16 | 4-4-4 |
|---|---|---|---|---|---|---|
| Random Hadamard R{1,2} | 49.8 | 49.6 | 49.5 | 50.0 | 51.4 | 51.5 |
| SpinQuant_no_had R{1,2} | 52.9 | 52.9 | 51.9 | 52.6 | 52.7 | 52.4 |
| Random Hadamard R{1,2,3,4} | 59.0 | 58.4 | 64.2 | 63.9 | 52.7 | 52.4 |
| SpinQuant_had R{1,2,3,4} | 61.0 | 60.5 | 65.8 | 65.5 | 68.4 | 68.6 |

The Mistral "Random Hadamard R{1,2,3,4}" entries (52.7, 52.4) are identical to the Mistral SpinQuant_no_had entries. The +15.7 / +16.2 headline gain rests on that row, so it may be a copy error in the table; I cannot verify from the PDF.

### Table 3 (p.8): which network to learn rotations on (LLaMA-2 7B, then GPTQ)

| Bits | Metric | Cayley on 4-4-KV | Cayley on 16-4-KV |
|---|---|---|---|
| 4-4-16 | 0-shot | 61.0 ±1.0 | 64.1 ±0.4 |
| 4-4-16 | Wiki | 6.7 ±0.07 | 5.9 ±0.00 |
| 4-4-4 | 0-shot | 60.9 ±0.6 | 64.0 ±0.3 |
| 4-4-4 | Wiki | 6.8 ±0.15 | 5.9 ±0.01 |

### Table 5 (p.9): vs QuaRot, 0-shot8 / Wiki

| | L3-8B 4-4-16 | L3-8B 4-4-4 | L3-70B 4-4-16 | L3-70B 4-4-4 |
|---|---|---|---|---|
| FP | 69.6 / 6.1 | | 74.5 / 2.8 | |
| QuaRot+RTN | 59.5 / 10.4 | 58.6 / 10.9 | 41.5 / 91.2 | 41.3 / 92.4 |
| SpinQuant_had+RTN | 64.6 / 7.7 | 64.1 / 7.8 | 70.1 / 4.1 | 70.1 / 4.1 |
| QuaRot+GPTQ | 63.8 / 7.9 | 63.3 / 8.0 | 65.4 / 20.4 | 65.1 / 20.2 |
| SpinQuant_had+GPTQ | 65.8 / 7.1 | 65.5 / 7.3 | 69.5 / 5.5 | 69.3 / 5.5 |

### Table 16 (p.20): RTN vs GPTQ on top of SpinQuant_had, W4A4KV16

| | L3-8B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|
| SpinQuant_had (RTN) | 64.6 / 7.7 | 61.8 / 6.1 | 65.8 / 5.4 | 71.1 / 3.9 |
| SpinQuant_had (GPTQ) | 65.8 / 7.1 | 64.1 / 5.9 | 67.2 / 5.2 | 71.0 / 3.8 |

Paper's reading (A.8 p.18): rotations give 6.5 to 20.9 points over prior methods; GPTQ adds up to 2.3.

### Table 17 (p.20): 4-bit weight-only

| Method | L2-7B | L2-13B | L2-70B |
|---|---|---|---|
| RTN | 63.6 / 7.2 | 57.9 / 6.4 | 69.2 / 4.6 |
| SmoothQuant | 59.1 / 7.5 | 63.3 / 6.1 | 70.2 / 4.1 |
| GPTQ | 64.5 / 11.3 | 64.7 / 5.6 | 71.9 / 3.9 |
| AWQ | – / 6.2 | – / 5.1 | – |
| SpinQuant_had | 65.9 / 5.6 | 68.5 / 5.0 | 72.6 / 3.5 |

### Table 18 (p.20): instruction-finetuned LLaMA 3.2, W4A8

| | 1B BF16 | 1B RTN | 1B SpinQuant | 3B BF16 | 3B RTN | 3B SpinQuant |
|---|---|---|---|---|---|---|
| MMLU 5-shot | 49.3 | 43.4 | 47.3 | 63.4 | 60.5 | 62.0 |
| TLDR9+ 1-shot rougeL | 16.8 | 14.9 | 16.7 | 19.0 | 19.1 | 19.2 |

### Table 19 (p.20): end-to-end SQNR (dB), LLaMA-2 7B W4A4, wiki2 test

| R = I | Random R | Learned R |
|---|---|---|
| -2.9 | 0.9 | 6.8 |

## 2, 3 and 4 bits

- **2-bit**: no results anywhere in the paper.
- **3-bit weights**: only W3A8 (Table 10, p.17), SpinQuant_had only. KV precision for this table is not stated.

| Model | FP | RTN | GPTQ | LLM-QAT | SpinQuant_had | Gap to FP (my arithmetic) |
|---|---|---|---|---|---|---|
| LLaMA-2 7B | 66.9 / 5.5 | 36.7 / 955.1 | 57.9 / 14.6 | 47.6 / 15.2 | 63.7 / 6.2 | 3.2 |
| LLaMA-2 13B | 68.3 / 5.0 | 37.6 / 167.8 | 51.2 / 10.8 | 35.3 / 256.6 | 66.7 / 5.4 | 1.6 |
| LLaMA-2 70B | 72.9 / 3.3 | 46.3 / 66.2 | 63.9 / 9.0 | – | 71.7 / 3.8 | 1.2 |
| LLaMA-3 1B | 56.9 / 13.4 | 40.2 / 2,097.6 | 45.1 / 90.8 | 45.9 / 46.9 | 52.2 / 17.2 | 4.7 |
| LLaMA-3 3B | 63.9 / 10.7 | 44.1 / 1,178.9 | 50.8 / 176.3 | 41.5 / 26.2 | 58.6 / 13.7 | 5.3 |
| LLaMA-3 8B | 69.6 / 6.1 | 43.5 / 196.2 | 51.4 / 9.4 | 40.8 / 14.9 | 65.5 / 7.5 | 4.1 |
| Mistral 7B | 71.0 / 5.4 | 40.3 / 167.1 | 42.9 / 29.3 | – | 69.0 / 5.8 | 2.0 |

  Paper's summary (A.2 p.14): gap reduced from 9.0-28.0 points to 1.2-5.3 points.

- **4-bit weights with 8-bit activations**: no_had already within 0.1-2.5 points of FP (p.5); Hadamard adds little (Table 1).
- **4-bit activations**: this is where the method matters. no_had leaves a 7.6-10.9 point gap on LLaMA-2 7B/13B; had closes it to 1.4-2.9 (Table 1, Sec. 4.2).
- **W3 vs W4 at A8, SpinQuant_had** (my comparison of Table 10 vs Table 1 4-8-16; KV setting of Table 10 unknown): 7B 63.7 vs 65.7; 13B 66.7 vs 68.1; 70B 71.7 vs 72.7; 1B 52.2 vs 56.5; 3B 58.6 vs 63.2; 8B 65.5 vs 68.4; Mistral 69.0 vs 69.9. Small models lose most going from 4 to 3 bits.
- No W3A4, no W2, no A3 results.

## Cross-layer / cross-block error interaction and propagation

- The objective is end-to-end cross-entropy (Eq. 2), so cross-layer interaction is handled implicitly by the loss, never modeled.
- $R_1$ is a single matrix shared by every block through the residual stream, so it couples all layers; $R_2$ is per layer.
- **Appendix B.2 (p.19, Figure 7c)**: after learning R, layer-level activation SQNR "improves significantly for a few layers, but does not change much for most layers, and even gets worse for one of the layers". Authors hypothesize (1) some layers have a disproportionate effect on the output or a disproportionately low SQNR, and (2) the optimizer rotates the residual basis to favor those layers at the cost of less important ones. Figure 7b tracks layer 27 attention out-projection. This is a hypothesis in the paper, not tested.
- **Table 3 (p.8)**: learning rotations with weight quantization in the loop and then running GPTQ is worse (61.0) than learning on activation-only quantization and leaving weight error to GPTQ (64.1). Evidence that the rotation objective and the layer-wise GPTQ compensation interact, and that double-counting weight error hurts.
- **GPTQ without rotation under activation quantization** can be worse than RTN: LLaMA-2 7B 4-8-16 Wiki 20.2 vs 7.9; Mistral 4-8-16 0-shot 51.7 vs 59.3 (Table 1). The paper does not explain this.
- **GPTQ on top of rotation is not always a gain**: LLaMA-3 70B, SpinQuant_had+RTN 70.1 / 4.1 vs +GPTQ 69.5 / 5.5 (Table 5); LLaMA-2 70B 71.1 vs 71.0 (Table 16). Not commented on in the text.
- No explicit error-propagation analysis (no per-block accumulated error curves beyond Figure 7).

## Compute cost

- Rotation optimization time (Sec. 4.1 p.6; Table 15 p.19): LLaMA-3 1B 13 min, 3B 18 min, 8B 30 min; LLaMA-2 7B 25 min, 13B 30 min, 70B about 3.5 h; Mistral-7B 16 min. GPTQ for comparison: 8 / 13 / 20 / 18 / 25 / 12 min (same order, no 70B). Hardware for these timings is not stated.
- Cayley SGD about 2x naive SGD per iteration (p.6).
- Inference, MacBook M1 Pro CPU, LLaMA-3 8B (Table 6, p.10): FP 16-16 177.15 ms/token; SpinQuant_no_had 4-8 58.88; SpinQuant_had 4-8 63.90. About 3x speedup; Hadamard adds about 8%.
- Inference, H100, LLaMA-3 70B, W-fp8-A-fp8 (Table 14, p.19), TTFT / TTIT ms, without vs with Hadamard: BS=1 T=4096 153.58 / 9.85 vs 158.25 / 10.15; BS=8 1205.47 / 10.6 vs 1243.48 / 10.94; BS=32 5008.25 / 13.83 vs 5147.59 / 14.2.

## Hidden assumptions and implementation tricks

- Requires a pre-norm architecture with RMSNorm scale folded into the next weight (footnote 2, p.5).
- Requires backpropagation through the full model on the calibration set, unlike layer-wise PTQ; memory footprint not reported.
- Rotations are learned on a W16 A4 network, not the target W4 network (Sec. 4.1, 4.3.2).
- Activation and KV quantizers: asymmetric, min-max, no clipping (A.4, Table 12 p.18). Clipping ratios tested: 0.9 activation, 0.95 KV. Table 12 values: 4-4-16 A-sym no clip 61.2 ±0.6 / 6.3 (RTN), 63.3 ±0.4 / 6.0 (GPTQ); A-asym no clip 61.8 ±0.4 / 6.1, 64.0 ±0.5 / 5.9; A-asym clip 62.1 ±0.6 / 6.0, 64.0 ±0.4 / 5.9. 4-4-4 rows all 61.4-61.5 RTN and 63.7 GPTQ.
- Activation granularity: Figure 2 caption (p.3) says channel-wise is unsupported on most hardware and rotation enables token-wise or tensor-wise quantization; Appendix C (p.20) refers to per-token activation quantization. The exact granularity used is not stated in one place.
- Weight quantizer details (per-channel, symmetric, clipping search) are not given beyond "standard GPTQ settings".
- The gradient through the quantizer is not specified; Eq. 5 is consistent with a straight-through estimator (my inference).
- Init is random Hadamard; FP-rotation init reaches the same result after optimization (Table 4).
- Footnote 1 (p.4) as extracted reads entries "±√n" and "2n" random Hadamard matrices; likely typeset as $\pm 1/\sqrt{n}$ and $2^n$, extraction ambiguous.

## Findings buried in appendices

- First-token outlier: in several activation layers the first token has large values in multiple channels; after rotation the outlier is spread over all channels of that token. Authors suggest removing it before SpinQuant as future work (Appendix C, p.20).
- SQNR is negative (-2.9 dB) for unrotated W4A4 LLaMA-2 7B; random R gives +3.8 dB, learning a further +5.9 dB (Table 19, p.19 text).
- 128 samples are as good as 800 for Wiki ppl (Table 11).
- Learned rotation helps few layers a lot and hurts one (Figure 7c).
- Weight-only W4: SpinQuant_had 13B 68.5 exceeds FP 68.3 (Table 17), within noise.
- GPU latency was measured with fp8, not int4 (A.6).

## Contradictions and inconsistencies

Stated by the paper against other work:
- QuaRot's random rotations give high variance; QuaRot+RTN on LLaMA-3 70B collapses to 41.5 / 41.3 (Table 5, Sec. 4.3.4). SpinQuant uses two online Hadamards per block vs four.
- QuIP/QuIP# need vector quantization kernels, which constrain deployment (Sec. 5 p.10); SpinQuant matches their W4 perplexity without VQ (p.7).
- Agrees with QuIP# that Hadamard beats random orthogonal (Sec. 2.2 p.4).

Internal, noticed while reading (my observations):
- Abstract says the gap to FP on LLaMA-3 8B is reduced "by up to 45.1% relative to QuaRot". From Table 5 I compute about 50% (RTN) and about 34-35% (GPTQ); 45.1% is not reproducible from the v4 tables.
- Sec. 4.3.4 cites QuaRot drops of "28.1 and 33.2" on a 70B model; Table 5 gives 74.5-41.5 = 33.0 and 74.5-41.3 = 33.2.
- Table 2 Mistral random-Hadamard R{1,2,3,4} row duplicates the no_had row (see above).
- Table 7 (p.15), LLaMA-2 70B 4-4-16 SmoothQuant row reads 69.5 71.7 29.0 66.6 73.1 45.1 67.4 39.4 with Avg 57.7, which looks column-shifted relative to neighbors; I cannot tell whether this is the PDF or extraction.
- Table 3 "Cayley on 4-4-KV" + GPTQ (61.0) is below Table 4 Cayley + RTN (61.6-61.8) at 4-4-16, so GPTQ gives nothing when the rotation already absorbed weight error.
- Table 10 header says W-A-KV but lists no bit setting per row.

## Limitations and open questions

- No 2-bit, no W3A4; activation quantization below 4 bits untested.
- Calibration sensitivity tested on one model, two datasets, two sample counts, perplexity only for sample count.
- Perplexity is evaluated on the same corpus family used for calibration (WikiText-2).
- Is there a closed-form optimal rotation given known outlier axes and magnitudes, and would it give the best quantized accuracy? Left to future work (Sec. 4.4 pp.9-10).
- Why GPTQ degrades at 70B on top of learned rotations is unexplained.
- Why learning R trades off per-layer SQNR (B.2) is only hypothesized.
- End-to-end loss on 800 samples with 0.26% trainable parameters: overfitting risk is argued away by parameter count, not measured on held-out domains beyond C4.
- Source of first-token outliers (Appendix C).
