# Outlier Suppression+ (OS+)

## Identity (as printed in the PDF)

- **Title (page 1):** "Outlier Suppression+: Accurate quantization of large language models by equivalent and effective shifting and scaling"
- **Title check:** matches the filename. One discrepancy: the header line that the extraction tool put at the top of the .txt (not part of the PDF) says "... equivalent and **optimal** shifting and scaling"; page 1 of this v3 PDF says "equivalent and **effective**". The page-1 wording is authoritative for this file. [FROM MEMORY: "optimal" was the title of earlier arXiv versions.]
- **Authors:** Xiuying Wei (1,2,3), Yunchen Zhang (2,5), Yuhang Li (4), Xiangguo Zhang (2), Ruihao Gong (1,2, corresponding), Jinyang Guo (1), Xianglong Liu (1)
- **Affiliations:** 1 State Key Lab of Software Development Environment, Beihang University; 2 SenseTime Research; 3 School of Computer and Communication Sciences, EPFL; 4 Yale University; 5 UESTC
- **arXiv:** 2304.09145v3 [cs.CL], 23 Oct 2023 (page 1 margin stamp)
- **Venue:** not printed in the PDF. Format (Limitations, Ethics Statement, "anonymous reviewers") is ACL-style. [FROM MEMORY: EMNLP 2023.]
- **Code:** https://github.com/ModelTC/Outlier_Suppression_Plus (p.1)

## Read coverage

- Source read: `ptq/inbox/text/OutlierSuppressionPlus-Corrected.txt` (page-marked text of the PDF), all 18 pages, in full.
- Main text p.1-9; references p.10-13 (skimmed as a list); Appendix A (related work, p.14), Appendix B (supplementary experiments, p.14-18 incl. Algorithm 1 and Tables 7-10), Appendix C (implementation details C.1/C.2, p.16-18): all read.
- Not readable from text: the graphical content of Figures 1-5. Fig. 1 and Fig. 5 have axis/label numbers in the extraction; **Fig. 3 (4-bit per-group OPT results) has no numbers in the text extraction**, and Fig. 4 has axis ticks only. I did not open the PDF images.
- Tables are extracted one cell per line with merged/shared cells dropped, so column assignment was reconstructed by position. Reconstructions were cross-checked against numbers quoted in the prose where possible (noted below). Table 9's "Avg." row is ambiguous (see below).

## Core problem

Activation quantization (W and A both quantized, "standard" = per-tensor activation, per-tensor or per-channel weight, static) of transformer LMs fails because of activation outliers. Two properties of those outliers:

1. **Concentration** (known from OS and SmoothQuant): outliers sit in a few fixed channels across inputs.
2. **Asymmetry across channels** (the new observation): different outlier channels sit on different sides of zero. Fig. 1a, p.2, OPT-66B: channel 8725 occupies (-97, -58), channel 6354 occupies (5.7, 43). Each channel's own range is about 40 and 39, but the per-tensor range is about 140 (-97 to 43) (p.2-3).

The paper also argues prior scaling rules are sub-optimal: OS reuses the LayerNorm gamma as scaling vector, SmoothQuant equalises activation/weight ranges heuristically; neither minimises the output change caused jointly by migration and quantization (p.1, p.3, p.5).

## Mathematics

Notation: $X \in \mathbb{R}^{T\times n}$ (tokens x channels), $z, s \in \mathbb{R}^n$ row vectors, $\odot/\oslash$ element-wise, next layer $W \in \mathbb{R}^{m\times n}$, $b \in \mathbb{R}^m$.

**Shift then scale** (Eq. 1-2, p.3-4):

$$\tilde X' = X - z, \qquad \tilde X = (X - z) \oslash s .$$

For a LayerNorm output this is implemented by rewriting the affine parameters: $\tilde\beta = (\beta - z)\oslash s$, $\tilde\gamma = \gamma \oslash s$ (p.4).

**Equivalence / migration into the next linear layer** (Eq. 3-4, p.4):

$$(\tilde X \odot s + z)W^\top + b = (\tilde X\odot s)W^\top + zW^\top + b = \tilde X (W^\top \odot s^\top) + (zW^\top + b)$$

so

$$\tilde W = W \odot \mathbf{1}s \ \ (\text{column } j \text{ of } W \text{ multiplied by } s_j), \qquad \tilde b = zW^\top + b .$$

The scale goes into the weight, the shift goes into the bias. Consequence the paper states only in Appendix C.1 (p.17): a model with no biases (LLaMA) has nowhere free to put $zW^\top$.

**Residual connection (Post-LN, BERT)** (p.4, Fig. 2b): the identity branch must become channel-wise multiply-and-add ($\tilde X \odot s + z$) to stay equivalent. This is a real extra op at inference, only for BERT.

**Shifting value** (Eq. 5, p.5): centre each channel's range at 0,

$$z_j = \frac{\max(X_{:,j}) + \min(X_{:,j})}{2}.$$

After this, tensor range = largest single-channel range (140 -> 40 in the Fig. 1 example).

**Scaling objective, single following linear layer** (Eq. 6, p.5):

$$\min_s \ \mathbb{E}\Big[\big\| Q\big((X-z)\oslash s\big)\,Q(W\odot s)^\top + \tilde b \;-\; (XW^\top + b)\big\|_F^2\Big].$$

This is a joint activation-and-weight output-MSE, contrasted with minimising $\|Q(\tilde X)-\tilde X\|$ and $\|Q(\tilde W)-\tilde W\|$ separately.

**Scaling objective, attention (three linears q/k/v share one $s$)** (Eq. 7, p.5):

$$\min_s \ \mathbb{E}\Big[\big\| \mathrm{softmax}(\tilde Q_q \tilde K_q^\top)\,\tilde V_q - \mathrm{softmax}(QK^\top)\,V \big\|_F^2\Big]$$

(normalisation and masking omitted in the paper). The loss is taken at the attention output rather than as a sum of three Eq. 6 terms.

**Reduction to one scalar** (Eq. 8, p.6): optimise an outlier threshold $t$ instead of $s$:

$$s_j = \max\!\Big(1.0,\ \frac{\max(X_{:,j} - z_j)}{t}\Big).$$

Channels whose shifted magnitude is below $t$ get $s_j = 1$ (untouched); channels above $t$ are squeezed into $(-t, t)$. $t$ is found by grid search.

## Algorithm (Algorithm 1, p.15)

```
Input: LayerNorm output X with params gamma, beta; next module M with W, b; grid size K
# 1. effective shift and scale
z_j   = (min(X[:,j]) + max(X[:,j])) / 2
best  = INF
for k = 1..K:
    t   = max(X - z) * k / K
    s_j = max(1.0, max(X[:,j] - z_j) / t)
    L_k = Eq.(6) (one linear) or Eq.(7) (attention q/k/v)
    if L_k < best: best = L_k; s* = s
# 2. equivalent transform
beta'  = (beta - z) / s*      ; gamma' = gamma / s*
b'     = z W^T + b            ; W'     = W * s*   (per input channel)
return transformed LayerNorm and next module
```

Then ordinary calibration is run on the transformed model (p.6, App. C.1): MinMax for OPT; Token-Wise Clipping (from the original OS) for BERT and BLOOM/BLOOMZ.

The value of K (grid size) is not stated anywhere in the PDF.

## Empirical numbers

Notation in the paper: INTk = k-bit weights **and** activations. INT8* = per-tensor weight quantization; plain INT8/INT6/INT4 = per-channel weights (p.6).

### BERT-base, GLUE, standard quantization (Table 1, p.6; full version Table 7, p.15)

Avg. over 8 GLUE tasks. FP32 = 83.8.

| Setting | MinMax | OMSE | Percentile | PEG | OS | OS+ |
|---|---|---|---|---|---|---|
| INT8* | 79.5 | 81.6 | - | 82.5 | 83.0 | 83.5 |
| INT8 (Table 7 only) | 82.3 | 82.9 | 82.9 | - | 84.0 | 83.6 |
| INT6 | 47.1 (T7) | 73.5 | 72.9 | - | 81.2 | 82.8 |
| INT4 | 29.5 (T7) | 41.1 | 57.0 | - | 62.7 | 78.2 |

- Prose (p.6-7): +1.6 over OS at 6-bit, +15.5 at 4-bit; remaining gap to FP at 4-bit is 5.6.
- **OS+ is worse than the original OS on INT8 per-channel** (83.6 vs 84.0, Table 7 p.15). This is not mentioned in the main text.
- INT4 per-task OS+ (Table 1): CoLA 50.0, MNLI 80.2, QNLI 85.4, SST-2 91.4, STS-B 86.5.

### BERT-large (Table 8, p.16)

FP32 avg 84.9. INT8*: MinMax 71.5, OMSE 78.1, Percentile 83.1, OS 83.9, OS+ 84.1. INT6: MinMax 38.1, OMSE 59.8, Percentile 62.8, OS 65.4, OS+ 83.7. Prose (p.16) quotes "18.7% enhancement" at 6-bit; 83.7 - 65.4 = 18.3 from the table, so the prose number does not match the table's Avg. column as extracted. No INT4 row for BERT-large.

### OPT / BLOOM / BLOOMZ, standard quantization (Table 2, p.7; eight tasks in Table 9, p.17)

Each cell: FP16 / INT8* / INT6. In the extraction the FP16 cell appears only on the ZeroQuant row (shared cell).

| Model | Method | PIQA | Winogrande | HellaSwag | LAMBADA |
|---|---|---|---|---|---|
| OPT-13B | ZeroQuant | 75.8 / 54.1 / 53.0 | 65.1 / 52.1 / 51.1 | 52.5 / 26.5 / 25.8 | 68.6 / 42.9 / 0.0 |
| | SmoothQuant | 76.0 / 73.5 | 64.9 / 60.3 | 52.2 / 49.2 | 68.3 / 65.2 |
| | OS+ | 76.4 / 75.8 | 65.0 / 64.0 | 52.3 / 51.7 | 68.3 / 65.7 |
| OPT-30B | ZeroQuant | 77.6 / 54.2 / 52.0 | 68.5 / 51.8 / 51.8 | 54.3 / 26.4 / 25.7 | 71.5 / 9.7 / 0.0 |
| | SmoothQuant | 77.2 / 66.7 | 68.2 / 55.0 | 54.2 / 37.4 | 71.0 / 13.4 |
| | OS+ | 77.4 / 77.4 | 68.0 / 68.9 | 54.2 / 53.7 | 70.8 / 69.6 |
| OPT-66B | ZeroQuant | 78.7 / 53.2 / 51.9 | 68.9 / 50.7 / 48.0 | 56.4 / 26.1 / 25.7 | 73.9 / 0.6 / 0.0 |
| | SmoothQuant | 78.3 / 52.0 | 68.3 / 52.1 | 55.9 / 26.5 | 72.9 / 0.0 |
| | OS+ | 78.7 / 77.5 | 69.0 / 69.4 | 56.2 / 55.8 | 73.0 / 72.7 |
| OPT-175B | ZeroQuant | 79.7 / 52.3 / 53.1 | 72.5 / 50.2 / 49.1 | 59.3 / 25.4 / 25.6 | 74.7 / 0.0 / 0.0 |
| | SmoothQuant | 79.7 / 52.6 | 71.2 / 49.1 | 58.9 / 26.0 | 74.6 / 0.5 |
| | OS+ | 79.6 / 80.0 | 72.5 / 71.7 | 59.2 / 58.5 | 74.7 / 74.2 |
| BLOOM-176B | ZeroQuant | 78.8 / 76.0 / 61.2 | 70.3 / 69.4 / 52.0 | 55.9 / 54.8 / 30.5 | 67.7 / 67.8 / 7.5 |
| | SmoothQuant | 77.7 / 76.7 | 68.6 / 67.6 | 54.1 / 52.1 | 69.2 / 60.2 |
| | OS+ | 78.4 / 78.1 | 69.8 / 70.3 | 55.2 / 54.8 | 68.0 / 69.2 |
| BLOOMZ-176B | ZeroQuant | 80.6 / 79.1 / 54.0 | 72.5 / 70.9 / 49.6 | 57.1 / 56.3 / 28.2 | 67.8 / 67.6 / 1.4 |
| | SmoothQuant | 79.7 / 80.0 | 70.8 / 69.9 | 56.3 / 55.0 | 68.7 / 65.2 |
| | OS+ | 79.9 / 79.9 | 71.3 / 70.6 | 56.7 / 56.4 | 68.8 / 69.2 |

- Reconstruction check: prose (p.7) says OS+ beats SmoothQuant on 6-bit OPT-175B by 32.5 on HellaSwag (58.5 - 26.0) and 27.4 on PIQA (80.0 - 52.6). Both match.
- SmoothQuant collapses at INT6 from OPT-30B upward (LAMBADA 13.4, 0.0, 0.5); OS+ stays within about 1 point of FP16.
- BLOOM is easier: at INT6 OS+ beats the best baseline by "about 2% points" (p.7).
- **Internal inconsistency between Table 2 and Table 9:** ZeroQuant LAMBADA INT8* is 42.9 / 9.7 / 0.6 / 0.0 for OPT-13B/30B/66B/175B in Table 2 (p.7) but 0.0 for all four in Table 9 (p.17). Other ZeroQuant cells agree between the two tables. Use with care.
- Table 9 adds ARC-challenge, ARC-easy, COPA, StoryCloze and an LLM.int8() row (marked as dynamic/fine-grained, extra overhead), plus an OS+ INT8 (per-channel) column. The "Avg." row in the extraction reads "Ours 65.5 65.5 65.5 64.7 | 67.0 66.9 66.8 66.7 | 68.8 68.5 68.6 68.0 | 71.1 71.0 71.1 71.1" for 13B/30B/66B/175B; I read these as FP16/INT8*/INT8/INT6 for OS+ but the row label layout is ambiguous in the extraction.

### LLaMA-1, per-token (dynamic) quantization, last FFN layer NOT quantized (Table 3, p.8)

FP16 / INT6 / INT4. WikiText2 is perplexity (lower better).

| Model | Method | PIQA | Winogrande | HellaSwag | WikiText2 PPL |
|---|---|---|---|---|---|
| 7B | MinMax | 77.37 / 77.26 / 55.98 | 66.93 / 66.54 / 49.64 | 72.99 / 71.78 / 32.28 | 5.68 / 6.00 / 473.97 |
| | SmoothQuant | 77.18 / 70.08 | 65.51 / 52.96 | 72.10 / 58.13 | 5.85 / 16.87 |
| | OS+ | 77.48 / 72.31 | 67.01 / 56.67 | 72.32 / 61.24 | 5.76 / 14.17 |
| 13B | MinMax | 79.05 / 78.56 / 50.65 | 70.09 / 69.53 / 50.28 | 76.22 / 75.26 / 26.34 | 5.09 / 5.58 / 3410.45 |
| | SmoothQuant | 78.45 / 66.49 | 69.69 / 51.78 | 75.20 / 58.95 | 5.25 / 56.75 |
| | OS+ | 78.73 / 75.03 | 69.53 / 61.17 | 75.74 / 67.21 | 5.22 / 18.95 |
| 30B | MinMax | 80.09 / 78.40 / 50.00 | 72.77 / 72.45 / 50.12 | 79.21 / 77.25 / 27.09 | 4.10 / 5.09 / 2959.15 |
| | SmoothQuant | 78.78 / 71.55 | 73.01 / 54.54 | 78.13 / 60.97 | 4.40 / 51.47 |
| | OS+ | 79.98 / 73.01 | 73.64 / 60.38 | 78.77 / 68.03 | 4.30 / 22.61 |
| 65B | MinMax | 80.85 / 77.58 / 50.27 | 77.11 / 69.46 / 49.33 | 80.73 / 78.72 / 24.59 | 3.56 / 5.25 / 14584.66 |
| | SmoothQuant | 78.40 / 65.02 | 74.30 / 51.14 | 78.57 / 59.78 | 3.77 / 19.37 |
| | OS+ | 80.47 / 74.43 | 75.14 / 61.72 | 79.76 / 67.65 | 3.65 / 9.33 |

Reconstruction check: prose (p.7) quotes +10.58 on Winogrande (65B: 61.72 - 51.14) and 10.04 PPL decrease (65B: 19.37 - 9.33); abstract/contributions quote +9.41 (65B PIQA: 74.43 - 65.02). All match.

### LLaMA-1, per-token, last FFN layer quantized (Table 10, p.18)

FP16 as above; INT6 / INT4 shown.

| Model | Method | PIQA | ARC-e | ARC-c | HellaSwag | Winogrande | WikiText2 PPL |
|---|---|---|---|---|---|---|---|
| 7B | MinMax | 77.53 / 53.37 | 52.36 / 29.88 | 40.35 / 25.09 | 70.98 / 30.98 | 64.72 / 52.01 | 6.22 / 430.33 |
| | SQ | 76.65 / 49.80 | 53.11 / 30.40 | 40.10 / 25.80 | 71.52 / 27.40 | 61.88 / 48.00 | 6.15 / 52.85 |
| | OS+ | 77.20 / 64.85 | 52.27 / 39.60 | 40.78 / 31.06 | 71.68 / 48.99 | 65.11 / 54.85 | 5.90 / 40.32 |
| 13B | MinMax | 77.42 / 51.14 | 57.66 / 27.61 | 42.75 / 26.28 | 74.72 / 25.92 | 65.75 / 49.88 | 5.76 / 1558 |
| | SQ | 77.80 / 55.55 | 56.36 / 34.51 | 42.58 / 26.71 | 75.11 / 41.56 | 68.11 / 48.70 | 5.50 / 79.35 |
| | OS+ | 78.24 / 62.62 | 57.83 / 37.67 | 43.43 / 30.46 | 74.96 / 52.21 | 68.59 / 51.07 | 5.37 / 53.64 |
| 30B | MinMax | 74.92 / 49.46 | 56.31 / 26.30 | 43.69 / 29.18 | 76.14 / 25.60 | 69.69 / 48.62 | 5.54 / 4958 |
| | SQ | 77.14 / 50.16 | 57.61 / 28.11 | 42.91 / 26.71 | 78.07 / 31.97 | 69.92 / 51.14 | 5.37 / 399.65 |
| | OS+ | 79.16 / 67.19 | 59.13 / 48.48 | 46.25 / 35.58 | 78.19 / 56.44 | 72.53 / 51.85 | 4.48 / 112.33 |
| 65B | MinMax | 77.58 / 49.95 | 55.18 / 26.39 | 45.56 / 26.79 | 78.36 / 25.35 | 69.3 / 48.78 | 5.98 / 54035 |
| | SQ | 77.97 / 61.81 | 54.67 / 40.15 | 44.62 / 32.08 | 77.51 / 46.19 | 72.61 / 50.83 | 4.00 / 112.02 |
| | OS+ | 79.76 / 71.06 | 56.31 / 49.49 | 44.37 / 37.12 | 79.00 / 58.76 | 73.48 / 53.08 | 3.82 / 32.60 |

FP16 (from the MinMax row): 7B 77.37/52.48/41.38/72.99/66.93/5.68; 13B 79.05/59.84/44.62/76.22/70.09/5.09; 30B 80.09/58.92/45.39/79.21/72.77/4.10; 65B 80.85/58.75/46.25/80.73/77.11/3.56.

Prose (p.16): OS+ beats others by about 5-14 points on the 4-task average at 4-bit and gives "four times PPL decrease" on WikiText2.

### 4-bit per-group OPT (Fig. 3, p.7)

Group sizes 1024 and 512, 4-bit. Text says OS+ outperforms, with a bigger margin at group size 1024, and the contributions list (p.2) calls the result "lossless". **No numeric values recoverable from the text extraction.**

### Ablations (Tables 4-5, p.8)

Columns: OPT-66B INT6 PIQA / Winogrande; BERT INT4 SST-2 / MNLI.

| Variant | PIQA | Wino | SST-2 | MNLI |
|---|---|---|---|---|
| Full OS+ (shift + scale) (T5) | 77.5 | 69.4 | 91.4 | 80.2 |
| Scaling only (T5 "- shifting" = T4 "scaling") | 76.5 | 66.5 | 89.3 | 77.7 |
| Scaling only, sum of per-layer losses instead of Eq. 7 (T4) | 74.5 | 57.4 | 89.1 | 77.1 |
| Scaling only, learn s directly, no threshold (T4) | Fail | Fail | 83.2 | 65.2 |
| No shift, no scale (T5) | 54.7 | 49.4 | 82.3 | 63.7 |

So scaling is the dominant component; shifting adds about 1-3 points (p.8). Note Table 4 was run without shifting.

### Error decomposition (Table 6, p.9)

Model/layer not identified in the caption or text (ranges resemble the OPT-66B example).

| Method | Act. range | Act. MSE | Weight range | Weight MSE | Output MSE |
|---|---|---|---|---|---|
| original | (-93.9, 31.6) | 209.8 | (-0.13, 0.13) | 0.001 | 18061.5 |
| OS | (-23.5, 15.7) | 142.9 | (-0.40, 0.41) | 0.006 | 6182.52 |
| SQ | (-3.5, 2.0) | 3.65 | (3.4, 3.5) | 0.43 | 3535.86 |
| OS+ scaling | (-8.4, 8.4) | 48.54 | (1.2, 1.3) | 0.02 | 1334.89 |

Lowest activation MSE (SQ) and lowest weight MSE (OS) each fail to give the lowest output MSE. The weight "range" entries for SQ "(3.4, 3.5)" and OS+ "(1.2, 1.3)" are printed that way (no minus sign) in the extraction; possibly a dropped sign, I cannot tell from text.

### Latency (Fig. 5, p.9)

FasterTransformer, INT8* vs FP16. Speedups printed in the figure: BERT-base-128 about 1.40-1.44x, BERT-large-256 about 1.30-1.54x, OPT-13B-64 (input 512, output 64) 1.46-1.51x across batch sizes. Text: "1.5x speedup" for LLMs and "comparable" for BERT despite the extra residual multiply-add. Which of each pair of BERT numbers is original-INT8* vs OS+-INT8* is not resolvable from the text.

## Calibration setup

- **128 randomly selected samples** (p.6, App. C.1 p.16).
- BERT: in-domain GLUE training data, batch size 32 (p.16). "A batch of data is first used to calculate effective shifting and scaling vectors. Then, calibration is conducted" (p.6), so z, s and t appear to be estimated from **one batch (32 samples for BERT)**, and the remaining calibration only sets quantizer ranges.
- OPT / BLOOM / BLOOMZ: 128 samples from PILE (described as one of the training datasets) (p.6, p.16).
- LLaMA: **WikiText2 used for calibration** (App. C.1, p.17), and WikiText2 perplexity is a reported metric in Tables 3 and 10. The split used for calibration is not stated.
- **Sequence length of calibration samples is not stated** anywhere in the PDF.
- Grid size K, random seeds, and number of runs are not stated. No error bars.
- **Calibration-sensitivity evidence: none.** No ablation over number of samples, dataset, seed or sequence length. The only related remarks are (a) normal channels "exhibit more variation over different inputs", which is the stated reason for not scaling them (p.5), and (b) learning s directly "is unstable and requires suitable hyperparameters, causing failure on LLMs" (p.8, Table 4). z and s depend on per-channel min/max, a statistic that is by construction sensitive to single extreme calibration tokens; the paper does not test this.

## 2 / 3 / 4-bit behaviour

- **No 2-bit or 3-bit results at all.** Bit-widths covered: 8, 6, 4, always W and A together.
- **4-bit under standard (static per-tensor activation) quantization: BERT-base only** (Table 1 / Table 7): OS+ 78.2 vs FP 83.8 (gap 5.6), OS 62.7, Percentile 57.0, OMSE 41.1, MinMax 29.5. No BERT-large INT4.
- **4-bit on LLMs only with fine-grained schemes:** per-token dynamic quantization on LLaMA (Tables 3, 10) and per-group on OPT (Fig. 3). Even so, 4-bit LLaMA is far from lossless: 7B WikiText2 PPL 5.68 -> 14.17 (Table 3) or 40.32 with the last FFN layer quantized (Table 10); 30B 4.10 -> 22.61 / 112.33.
- 6-bit is where OS+ separates from SmoothQuant on large OPT (Table 2); 8-bit is essentially solved by all scaling methods.
- 4-bit W4A4 PPL is non-monotone in model size (Table 3: 14.17, 18.95, 22.61, 9.33 for 7B/13B/30B/65B), not discussed.

## Cross-layer / cross-block error and propagation

- The method is strictly **local**: each (LayerNorm output -> following linear or attention) site is optimised independently against its own FP output (Eq. 6, 7). There is no block-wise or end-to-end reconstruction and no feeding of quantized upstream activations into the objective; whether X in Eq. 6 comes from the FP or the already-transformed/quantized prefix is not stated.
- The only "interaction" modelled is activation x weight within one site (Table 6) and q/k/v sharing one s inside attention (Eq. 7). Table 4 shows that modelling this intra-module interaction matters: summing three per-layer losses costs 2.0 PIQA and 9.1 Winogrande on OPT-66B INT6.
- The phrase on p.8 that output change "encapsulates their information to later forward pass" is the only gesture at propagation. No measurement of error accumulation across depth.
- Appendix A (p.14) flags a constraint: s must act on the same channel index in activation and weight; QLLM (Liu et al., 2023) is cited as relaxing this via channel splitting/merging.

## Compute cost

- About **20 minutes** to produce shift/scale values for OPT-175B, offline (p.9). Hardware/GPU count not stated. No training or gradients (grid search only).
- Inference: zero overhead for OPT/BLOOM (fused into LayerNorm and next weights/bias); BERT (Post-LN) needs a channel-wise multiply-add on the residual path (p.4, p.9).

## Hidden assumptions and implementation tricks

- **Shifting is switched off for LLaMA** because it has no biases (App. C.1, p.17). All LLaMA results (Tables 3, 10) are therefore scaling-only OS+, i.e. the headline "new" component is absent in the only 4-bit LLM tables.
- LLaMA results use **per-token dynamic** activation quantization (ZeroQuant style), which the paper itself marks elsewhere (Table 9 footnote) as bringing extra computation overhead; the "no extra inference burden" claim applies to the standard static setting.
- Table 3 (main text) **leaves the last FFN layer's input unquantized**; the harder, complete setting is only in appendix Table 10. LLaMA's FFN last-layer input (element-wise product of two activations) can exceed 600 in magnitude (p.7).
- BERT and BLOOM/BLOOMZ results additionally use **Token-Wise Clipping** from the original OS; clipping ratios were searched: 0.5% / 1.5% for 8-/6-bit BLOOM, 0.0% / 0.5% for BLOOMZ (p.17). What data the ratios were searched on is not stated.
- Baseline tuning: Percentile hyper-parameter searched on the **dev set** over [0.999, 0.9999, 0.99999]; SmoothQuant alpha searched "for lower bits" (p.17-18). ZeroQuant INT8* was re-implemented with per-group weights "according to its description".
- Only channels above threshold t are scaled; $s_j \ge 1$ always, so the method never scales a channel up.
- z uses mid-range (min+max)/2, not the mean.
- LLaMA metrics are normalised accuracy where available (p.17), unlike OPT tables.

## Findings buried in appendices

- OS+ loses to OS on BERT-base INT8 per-channel (83.6 vs 84.0, Table 7).
- GLUE tasks that are sensitive to fine-tuning hyper-parameters (CoLA, RTE) are also the ones that quantize worst; authors suggest a link between quantization and robustness (p.15-16).
- BERT-large is harder than BERT-base: MinMax INT8* drops about 13 points; OS fails at 6-bit (65.4) (Table 8).
- LLaMA shift omission, WikiText2 calibration, and the quantized-last-FFN-layer results (above).
- Table 9's LLM.int8() rows show INT8 dynamic mixed-precision is essentially lossless, as a reference.

## Contradictions with other work stated by the paper

- Against **SmoothQuant**: equalising activation and weight ranges is a heuristic lacking "quantitative evaluation of their output change"; it gives the smallest activation MSE but not the smallest output MSE (Table 6), and collapses at INT6 on OPT-30B and larger (Table 2).
- Against **Outlier Suppression (own prior work)**: using LayerNorm gamma as the scaling vector "might not always be consistent with the outlier distribution" and ignores the following weight; smallest weight MSE but poor output MSE (Table 6).
- Both are said to "waste a large portion of quantization levels" on cross-channel asymmetry (p.3).
- Against **ZeroQuant / LLM.int8() / PEG**: fine-grained or mixed schemes "might hurt the quantization acceleration effect" (p.1).

## Limitations and open questions

Stated by the authors (p.9): the origin of the outliers and of their asymmetry is not understood; would need analysis of the training pipeline.

Not addressed in the paper (my reading):
- No results below 4 bits; no weight-only setting (e.g. W4A16, W3A16), so no direct comparison with GPTQ/AWQ, which are cited only as related work (p.14).
- No static 4-bit result on any LLM.
- No calibration-size, seed or dataset sensitivity study, despite min/max statistics and a single batch for z, s.
- Calibrating on WikiText2 and reporting WikiText2 PPL for LLaMA.
- Table 2 vs Table 9 disagreement on ZeroQuant LAMBADA INT8*; "18.7%" in prose vs 18.3 from Table 8.
- Grid size K and calibration sequence length unreported.
- Local objective only; no evidence on how per-site optimal t interacts across depth.
