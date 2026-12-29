# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

- **Source file:** `ptq/inbox/pdf/GPTQ.pdf` (16 pages). Title on page 1 matches the filename.
- **Authors / affiliations (p.1):** Elias Frantar (IST Austria, corresponding), Saleh Ashkboos (ETH Zurich), Torsten Hoefler (ETH Zurich), Dan Alistarh (IST Austria & NeuralMagic).
- **Venue / date / id (p.1):** "Published as a conference paper at ICLR 2023"; arXiv:2210.17323v2 [cs.LG], 22 Mar 2023.
- **Code (p.1):** https://github.com/IST-DASLab/gptq
- **Name (p.2 footnote 1):** merges "OPT" model family with "PTQ".

## Read coverage

All 16 pages read from a pypdf text extraction: main text pp.1-9, acknowledgments/ethics/reproducibility p.10, references pp.10-12, appendices A.1-A.4 pp.13-16 (Tables 8-22). Figures 1-4 were seen only as extracted axis labels and captions, not as images, so no values were read off curves. Equations (2), (3), (5) were flattened by extraction; they are reconstructed below from the flattened text and are unambiguous. All table values were legible; none garbled.

## Core problem

One-shot (post-training, no retraining) weight quantization of very large generative transformers (OPT up to 175B, BLOOM up to 176B) to 3-4 bits. Prior work at this scale (ZeroQuant, LLM.int8(), nuQmm) only uses round-to-nearest (RTN), which is accurate at 8 bits but fails at higher compression (p.2-3). Accurate PTQ methods (AdaRound, BRECQ, OBQ) work up to about 100M parameters in a few GPU hours and do not scale (p.3).

## Mathematics

### Layer-wise objective (Eq. 1, p.3)

For a linear layer with weights $W$ and calibration inputs $X$ (from $m$ data points):

$$\arg\min_{\hat W} \; \lVert WX - \hat W X \rVert_2^2 .$$

Assumptions stated (p.3): the quantization grid is fixed beforehand; individual weights move freely.

### OBQ step (Eq. 2-3, p.4)

The objective separates over rows of $W$. For one row $w$, the objective is quadratic with Hessian $H_F = 2 X_F X_F^\top$, where $F$ is the set of still-unquantized weights. Greedy choice and compensation:

$$w_q = \arg\min_{w_q} \frac{(\mathrm{quant}(w_q) - w_q)^2}{[H_F^{-1}]_{qq}}, \qquad
\delta_F = -\,\frac{w_q - \mathrm{quant}(w_q)}{[H_F^{-1}]_{qq}} \,(H_F^{-1})_{:,q}. \tag{2}$$

Derivation sketch [FROM MEMORY, the paper states the result and cites OBS/OBQ]: minimise $\tfrac12 \delta^\top H \delta$ subject to $e_q^\top \delta + w_q = \mathrm{quant}(w_q)$. Lagrangian $L = \tfrac12\delta^\top H\delta + \lambda\,(e_q^\top\delta + w_q - \mathrm{quant}(w_q))$ gives $\delta = -\lambda H^{-1} e_q$; substituting into the constraint gives $\lambda = (w_q - \mathrm{quant}(w_q))/[H^{-1}]_{qq}$, hence Eq. (2), with loss increase $\tfrac12 (w_q-\mathrm{quant}(w_q))^2/[H^{-1}]_{qq}$.

Removing index $q$ from the inverse by one Gaussian-elimination step:

$$H_{-q}^{-1} = \Big( H^{-1} - \frac{1}{[H^{-1}]_{qq}}\, H^{-1}_{:,q} H^{-1}_{q,:} \Big)_{-q}. \tag{3}$$

(The extracted text shows the subscript as "−p"; read as $-q$.)

OBQ cost for a $d_{row}\times d_{col}$ matrix: $O(d_{row}\cdot d_{col}^3)$ (p.4). ResNet-50 (25M params) takes about 1 hour on one GPU (p.4).

### Step 1: arbitrary fixed order (p.4)

Empirical claim: greedy order gives only a small gain over an arbitrary order, especially on large heavily-parametrised layers. Suggested reason: weights with large individual error get quantized late in greedy order when few unquantized weights remain to compensate. Consequence: quantize all rows in the same column order, so $F$ and $H_F^{-1}$ are shared by all rows ($H_F$ depends only on inputs). Eq. (3) is applied $d_{col}$ times rather than $d_{row}\cdot d_{col}$ times. Complexity falls to

$$O(\max\{d_{row}\cdot d_{col}^2,\; d_{col}^3\}),$$

a factor $\min\{d_{row}, d_{col}\}$ reduction (p.4). No table quantifies the greedy-vs-fixed gap directly; the only evidence is Table 8 (OBQ vs GPTQ).

### Step 2: lazy batch updates (Eq. 4-5, p.5)

Rounding of column $i$ depends only on updates to column $i$, so updates to later columns can be deferred. Process $B = 128$ columns at a time, confining updates to the block and the $B\times B$ block of $H^{-1}$, then apply a global update with index set $Q$:

$$\delta_F = -\,(w_Q - \mathrm{quant}(w_Q))\,\big([H_F^{-1}]_{QQ}\big)^{-1} (H_F^{-1})_{:,Q}, \tag{4}$$

$$H_{-Q}^{-1} = \Big( H^{-1} - H^{-1}_{:,Q}\big([H^{-1}]_{QQ}\big)^{-1} H^{-1}_{Q,:} \Big)_{-Q}. \tag{5}$$

No change to theoretical compute; addresses the memory-throughput bottleneck. Claimed "an order of magnitude speedup for very large models in practice" (p.5), no table.

### Step 3: Cholesky reformulation (p.5)

Problem: $H_F^{-1}$ can become indefinite from accumulated numerical error (repeated Eq. 5, including the extra inversion), producing arbitrarily bad layers. Reported to occur almost certainly for at least a few layers in models larger than a few billion parameters.

Dampening: add $\lambda$ = 1% of the average diagonal value to the diagonal of $H$. Sufficient for small models, not for large ones.

Key observation: when quantizing weight $q$, the only information needed from $H_{F_q}^{-1}$ is row $q$ from the diagonal onward. The sequence of row removals by Eq. (3) on symmetric $H^{-1}$ is a Cholesky decomposition, except that Cholesky divides row $q$ by $([H_{F_q}^{-1}]_{qq})^{1/2}$. So all needed rows are precomputed with a Cholesky kernel:

$$H^{-1} \leftarrow \mathrm{Cholesky}(H^{-1})^\top \quad (\text{upper triangular}).$$

With mild dampening this is reported robust on huge models, with a further speedup.

## Algorithm (Algorithm 1, p.5)

Input: $W$, $H^{-1} = (2XX^\top + \lambda I)^{-1}$, blocksize $B$.

```
Q <- 0 (d_row x d_col)            # quantized output
E <- 0 (d_row x B)                # block quantization errors
Hinv <- Cholesky(Hinv)^T          # upper-triangular inverse-Hessian information
for i = 0, B, 2B, ...:
    for j = i, ..., i+B-1:
        Q[:, j]      <- quant(W[:, j])
        E[:, j-i]    <- (W[:, j] - Q[:, j]) / Hinv[j, j]
        W[:, j:i+B]  <- W[:, j:i+B] - E[:, j-i] * Hinv[j, j:i+B]      # in-block update
    W[:, i+B:] <- W[:, i+B:] - E * Hinv[i:i+B, i+B:]                   # lazy global update
```

Model-level procedure (p.6): load one transformer block (6 linear layers) at a time; accumulate layer Hessians; quantize; then pass the block inputs through the fully quantized block to produce inputs for the next block.

## Calibration setup

- 128 random segments of 2048 tokens from the C4 dataset (p.6). No task-specific data; authors call results "zero-shot".
- C4 perplexity is therefore not fully zero-shot, since calibration is sampled from the C4 training set (captions of Tables 11 and 12, p.14).
- Grid: standard uniform per-row asymmetric quantization on the min-max grid, as in LLM.int8() (p.6). RTN baseline uses exactly the same grid (p.6).
- Embeddings and output layer are kept in FP16 (p.8).
- Evaluation perplexity: validation set concatenated with two linebreaks as separators, tokenized with the default HF tokenizer, split into non-overlapping 2048-token segments (A.2.1, p.13). Zero-shot tasks follow the EleutherAI harness, samples evaluated separately without padding (p.13).

**Calibration sensitivity evidence: none.** The paper has no ablation over number of calibration samples, sequence length, calibration dataset, or random seed. No variance or repeated-run numbers are reported anywhere. The only related statement is that "a tiny amount of randomly-chosen data" is used (p.10, ethics statement).

## Empirical numbers

### Vision models, ImageNet accuracy (Table 1, p.7)

| Method | RN18 4bit | RN18 3bit | RN50 4bit | RN50 3bit |
|---|---|---|---|---|
| FP baseline | 69.76 | | 76.13 | |
| AdaRound | 69.34 | 68.37 | 75.84 | 75.14 |
| AdaQuant | 68.12 | 59.21 | 74.68 | 64.98 |
| BRECQ | 69.37 | 68.47 | 75.88 | 75.32 |
| OBQ | 69.56 | 68.69 | 75.72 | 75.24 |
| GPTQ | 69.37 | 67.88 | 75.71 | 74.87 |

On par at 4-bit, slightly worse than the best at 3-bit; takes under 1 minute versus about 1 hour (p.6).

### OBQ vs GPTQ on small language models (Table 8, p.13)

| Method | BERT-base F1 4bit | 3bit | OPT-125M PPL 4bit | 3bit |
|---|---|---|---|---|
| baseline | 88.53 | | 27.66 | |
| OBQ | 88.23 | 85.29 | 32.52 | 69.32 |
| GPTQ | 88.18 | 86.02 | 31.12 | 53.85 |

Authors' explanation for GPTQ beating OBQ at 3-bit: OBQ heuristics such as early outlier rounding may need adjusting for non-vision models (p.6).

### Runtime, single A100 80GB (Table 2, p.7)

| OPT | 13B | 30B | 66B | 175B |
|---|---|---|---|---|
| Runtime | 20.9m | 44.9m | 1.6h | 4.2h |

| BLOOM | 1.7B | 3B | 7.1B | 176B |
|---|---|---|---|---|
| Runtime | 2.9m | 5.2m | 10.0m | 3.8h |

Reference point: ZeroQuant-LKD reports 3 hours for a 1.3B model on the same hardware (p.6).

### OPT, WikiText2 perplexity (Table 3, p.7)

| | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B | 175B |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 27.65 | 22.00 | 14.63 | 12.47 | 10.86 | 10.13 | 9.56 | 9.34 | 8.34 |
| RTN | 4 | 37.28 | 25.94 | 48.17 | 16.92 | 12.10 | 11.32 | 10.98 | 110 | 10.54 |
| GPTQ | 4 | 31.12 | 24.24 | 15.47 | 12.87 | 11.39 | 10.31 | 9.63 | 9.55 | 8.37 |
| RTN | 3 | 1.3e3 | 64.57 | 1.3e4 | 1.6e4 | 5.8e3 | 3.4e3 | 1.6e3 | 6.1e3 | 7.3e3 |
| GPTQ | 3 | 53.85 | 33.79 | 20.97 | 16.88 | 14.86 | 11.61 | 10.27 | 14.16 | 8.68 |

### BLOOM, WikiText2 perplexity (Table 4, p.7)

| | Bits | 560M | 1.1B | 1.7B | 3B | 7.1B | 176B |
|---|---|---|---|---|---|---|---|
| full | 16 | 22.42 | 17.69 | 15.39 | 13.48 | 11.37 | 8.11 |
| RTN | 4 | 25.90 | 22.00 | 16.97 | 14.76 | 12.10 | 8.37 |
| GPTQ | 4 | 24.03 | 19.05 | 16.48 | 14.20 | 11.73 | 8.21 |
| RTN | 3 | 57.08 | 50.19 | 63.59 | 39.36 | 17.38 | 571 |
| GPTQ | 3 | 32.31 | 25.08 | 21.11 | 17.40 | 13.47 | 8.64 |

### 175B-scale summary (Table 5, p.8)

| Method | Bits | OPT Wiki2 | OPT PTB | OPT C4 | OPT LAMB. | BLOOM Wiki2 | BLOOM PTB | BLOOM C4 | BLOOM LAMB. |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | 8.34 | 12.01 | 10.13 | 75.59 | 8.11 | 14.59 | 11.71 | 67.40 |
| RTN | 4 | 10.54 | 14.22 | 11.61 | 71.34 | 8.37 | 15.00 | 12.04 | 66.70 |
| GPTQ | 4 | 8.37 | 12.26 | 10.28 | 76.80 | 8.21 | 14.75 | 11.81 | 67.71 |
| RTN | 3 | 7.3e3 | 8.0e3 | 4.6e3 | 0 | 571. | 107. | 598. | 0.17 |
| GPTQ | 3 | 8.68 | 12.68 | 10.67 | 76.19 | 8.64 | 15.57 | 12.27 | 65.10 |
| GPTQ | 3/g1024 | 8.45 | 12.48 | 10.47 | 77.39 | 8.35 | 15.01 | 11.98 | 67.47 |
| GPTQ | 3/g128 | 8.45 | 12.37 | 10.36 | 76.42 | 8.26 | 14.89 | 11.85 | 67.86 |

### 2-bit with grouping, WikiText2 perplexity (Table 7, p.9)

| Model | FP16 | g128 | g64 | g32 | 3-bit |
|---|---|---|---|---|---|
| OPT-175B | 8.34 | 9.58 | 9.18 | 8.94 | 8.68 |
| BLOOM | 8.11 | 9.55 | 9.17 | 8.83 | 8.64 |

Ternary (-1, 0, +1) with group size 8: 9.20 WikiText2 PPL on OPT-175B (p.9, text only).

### Inference latency, OPT-175B 3-bit, batch 1, 128-token generation (Table 6, p.8)

| GPU | FP16 | 3bit | Speedup | GPU reduction |
|---|---|---|---|---|
| A6000 48GB | 589ms | 130ms | 4.53x | 8 -> 2 |
| A100 80GB | 230ms | 71ms | 3.24x | 5 -> 1 |

Memory: 3-bit OPT-175B is about 63GB including FP16 embeddings and output layer, plus about 9GB key/value cache at 2048 tokens; fits one 80GB A100. The 4-bit model would not fully fit. FP16 needs 5x80GB, LLM.int8() needs 3 (p.8).

### Appendix perplexity tables (p.14)

Table 9, OPT on PTB:

| | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B | 175B |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 38.99 | 31.08 | 20.29 | 17.97 | 15.77 | 14.52 | 14.04 | 13.36 | 12.01 |
| RTN | 4 | 53.89 | 36.79 | 57.30 | 31.05 | 18.84 | 16.51 | 15.40 | 225.66 | 14.22 |
| GPTQ | 4 | 45.17 | 34.52 | 21.85 | 19.14 | 16.56 | 14.94 | 14.26 | 13.81 | 12.26 |
| RTN | 3 | 1.4e3 | 88.04 | 1.3e4 | 1.4e4 | 5.7e3 | 2.8e3 | 1.2e3 | 5.0e3 | 8.0e3 |
| GPTQ | 3 | 73.19 | 47.08 | 32.10 | 24.81 | 21.88 | 16.68 | 15.36 | 28.12 | 12.86 |

Table 10, BLOOM on PTB:

| | Bits | 560M | 1.1B | 1.7B | 3B | 7.1B | 176B |
|---|---|---|---|---|---|---|---|
| full | 16 | 43.69 | 57.96 | 30.00 | 25.34 | 20.83 | 14.59 |
| RTN | 4 | 51.10 | 66.85 | 33.58 | 27.68 | 22.42 | 15.00 |
| GPTQ | 4 | 46.97 | 62.47 | 31.84 | 26.49 | 21.67 | 14.75 |
| RTN | 3 | 126. | 185. | 106. | 66.78 | 35.04 | 107. |
| GPTQ | 3 | 70.35 | 87.04 | 46.11 | 34.02 | 26.14 | 15.57 |

Table 11, OPT on C4:

| | Bits | 125M | 350M | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B | 175B |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 16 | 26.56 | 22.59 | 16.07 | 14.34 | 12.71 | 12.06 | 11.44 | 10.99 | 10.13 |
| RTN | 4 | 33.91 | 26.21 | 24.51 | 18.43 | 14.36 | 13.36 | 13.46 | 309. | 11.61 |
| GPTQ | 4 | 29.22 | 24.63 | 16.97 | 15.00 | 13.18 | 12.26 | 11.57 | 11.23 | 10.28 |
| RTN | 3 | 834 | 55.49 | 5.2e3 | 1.1e4 | 5.3e3 | 3.1e3 | 1.4e3 | 3.5e3 | 4.6e3 |
| GPTQ | 3 | 42.41 | 31.33 | 21.63 | 18.17 | 17.14 | 13.34 | 12.23 | 14.59 | 10.67 |

Table 12, BLOOM on C4:

| | Bits | 560M | 1.1B | 1.7B | 3B | 7.1B | 176B |
|---|---|---|---|---|---|---|---|
| full | 16 | 26.60 | 22.05 | 19.49 | 17.49 | 15.20 | 11.71 |
| RTN | 4 | 29.89 | 24.44 | 21.26 | 18.76 | 16.06 | 12.04 |
| GPTQ | 4 | 28.00 | 23.25 | 20.55 | 18.10 | 15.60 | 11.81 |
| RTN | 3 | 67.49 | 60.71 | 113. | 80.49 | 22.59 | 598. |
| GPTQ | 3 | 35.78 | 28.83 | 25.34 | 21.25 | 17.67 | 12.27 |

### Appendix zero-shot tables (pp.15-16), selected rows

Full tables are 13-22: LAMBADA (13, 14), PIQA (15, 16), ARC-easy (17, 18), ARC-challenge (19, 20), StoryCloze (21, 22). Largest-model and notable rows:

| Task (table) | Model | full | RTN 4 | GPTQ 4 | RTN 3 | GPTQ 3 |
|---|---|---|---|---|---|---|
| LAMBADA (T13) | OPT-175B | 75.59 | 71.34 | 76.80 | 0.00 | 76.19 |
| LAMBADA (T13) | OPT-66B | 74.93 | 13.08 | 74.50 | 2.00 | 57.02 |
| LAMBADA (T13) | OPT-125M | 39.16 | 18.34 | 34.74 | 0.10 | 13.93 |
| LAMBADA (T14) | BLOOM-176B | 67.40 | 66.70 | 67.71 | 0.17 | 65.10 |
| PIQA (T15) | OPT-175B | 81.07 | 78.23 | 81.00 | 51.25 | 80.03 |
| PIQA (T16) | BLOOM-176B | 79.16 | 79.00 | 79.00 | 53.32 | 77.70 |
| ARC-easy (T17) | OPT-175B | 71.04 | 63.93 | 68.69 | 26.77 | 65.36 |
| ARC-easy (T18) | BLOOM-176B | 67.47 | 66.33 | 67.42 | 28.87 | 62.84 |
| ARC-challenge (T19) | OPT-175B | 43.94 | 37.71 | 42.75 | 23.81 | 41.04 |
| ARC-challenge (T20) | BLOOM-176B | 44.97 | 43.17 | 44.20 | 24.74 | 40.70 |
| StoryCloze (T21) | OPT-175B | 79.82 | 78.04 | 80.08 | 46.47 | 78.04 |
| StoryCloze (T22) | BLOOM-176B | 76.89 | 76.00 | 76.32 | 48.50 | 75.37 |

## 2 vs 3 vs 4 bits

- **4-bit:** GPTQ is near lossless on the largest models: OPT-175B WikiText2 8.34 -> 8.37 (+0.03), BLOOM-176B 8.11 -> 8.21 (Tables 3, 4). RTN is usable on BLOOM (8.37) but degrades OPT-175B to 10.54, worse than FP16 OPT-13B at 10.13 (p.7). Small models still lose noticeably with GPTQ: OPT-125M 27.65 -> 31.12, OPT-350M 22.00 -> 24.24 (Table 3). RTN has erratic failures at 4-bit: OPT-1.3B 48.17, OPT-66B 110 (Table 3).
- **3-bit:** RTN collapses on OPT at all sizes except 350M (64.57) and on BLOOM-176B (571) (Tables 3, 4). GPTQ degrades gracefully with size: OPT-175B 8.68 (+0.34), OPT-30B 10.27 (+0.71), OPT-6.7B 14.86 (+4.0), OPT-125M 53.85 (+26.2). Grouping recovers part of the 3-bit gap: OPT-175B 8.45 at g1024 (about 0.02 extra bits) and 8.45 at g128 (about 0.15 extra bits); BLOOM-176B 8.35 and 8.26 (Table 5, p.7-8).
- **2-bit:** only reported with grouping and only for the two largest models (Table 7, p.9). About 2.2 bits (g128, FP16 scale plus 2-bit zero point per group): 9.58 / 9.55, under 1.5 points increase. About 2.6 bits (g32): 8.94 / 8.83, 0.6-0.7 increase, slightly worse than vanilla 3-bit (8.68 / 8.64). Vanilla per-row 2-bit is not reported, and no 2-bit number is given for any model under 175B. Ternary g8: 9.20 on OPT-175B.
- **Size trend:** larger models are easier to quantize, with OPT-66B as the stated exception (p.7). OPT-66B 3-bit GPTQ: 14.16 WikiText2 vs 10.27 for 30B; PTB 28.12 vs 15.36; LAMBADA 57.02 vs 69.69 (Tables 3, 9, 13). Footnote 2 (p.7) attributes this to a significant fraction of dead units in early layers of that checkpoint.
- **BLOOM vs OPT:** method gaps are smaller on BLOOM; authors suggest BLOOM may be easier to quantize (p.7).
- **Grouping at 4-bit:** Figure 4 (p.9) is said to show significantly reduced loss for medium OPT models (1.3B to 30B) with g1024 and g128; no numeric table accompanies it.

## Cross-layer / cross-block error and propagation

- The objective is strictly per-layer (Eq. 1); there is no cross-layer or block-level loss term.
- The only cross-layer mechanism is sequential input propagation (p.6): after a block is quantized, its inputs are passed through the quantized block to give the next block's inputs, so each layer's Hessian is built from inputs of the partially quantized model, not the full-precision one. Stated to bring "noticeable improvements at negligible extra cost"; no ablation number.
- Granularity detail: Hessians for the 6 layers of a block are accumulated with that block loaded, then quantized (p.6). The text does not say whether the layers inside one block see each other's quantized outputs; it only specifies that propagation happens after the whole block is quantized.
- The target in Eq. (1) is $WX$ with the same $X$ on both sides, so with quantized-model inputs the layer matches its own FP weights on perturbed inputs; it does not correct toward the FP model's original activations. The paper does not discuss this distinction.
- No analysis of error accumulation with depth, and no per-layer error plots.
- BRECQ's joint optimisation within a residual block is mentioned only as related work (p.3).

## Compute cost

- All models quantized on a single A100 80GB (p.6). OPT-175B 4.2h, BLOOM-176B 3.8h (Table 2).
- Per-layer complexity $O(\max\{d_{row} d_{col}^2, d_{col}^3\})$ (p.4).
- Claimed more than three orders of magnitude speedup over OBQ (p.3); small models under 1 minute vs about 1 hour (p.6).
- Memory: one block on GPU at a time, so compression needs much less memory than running the FP model (p.6).
- Decompression for compute-bound large-batch use: under 1.5ms on A100, under 3ms on A6000, against 76ms / 365ms for the OPT-175B FC2 layer at batch 16x1024 tokens (A.2.2, p.13).

## Hidden assumptions and implementation tricks

- Fixed min-max grid chosen before compensation; no clipping search or grid optimisation in the vanilla setting.
- With grouping, group parameters are determined during the layer's quantization using the most current updated weights (p.8).
- Column order is plain index order; no ordering heuristic.
- $B = 128$ lazy block size; $\lambda$ = 1% of mean Hessian diagonal, always (p.5).
- Hessian uses $2XX^\top$ summed over all calibration tokens; nothing is said about normalisation or precision of accumulation.
- Weights only; no activation quantization (p.2, p.9).
- Embeddings and output head left in FP16 (p.8), so the average bits per parameter of the whole model is above the nominal bitwidth.
- Speedups come from a custom quantized-matrix x FP-vector kernel that is memory-bound; no gain on the multiplications themselves (p.2, p.8). Communication cost under 5% of runtime even with 8 GPUs (p.13).

## Findings buried in appendices

- C4 perplexity is not zero-shot because calibration comes from C4 train (Tables 11, 12 captions, p.14).
- StoryCloze results (Tables 21, 22, p.16) appear only in the appendix; the main text lists LAMBADA, ARC and PIQA only (p.8).
- GPTQ sometimes exceeds FP16 on zero-shot tasks at 4-bit and even 3-bit: OPT-175B LAMBADA 76.80 (4-bit) and 76.19 (3-bit) vs 75.59; 77.39 at 3-bit/g1024 (Tables 5, 13). No explanation offered; no variance reported.
- BLOOM RTN 3-bit beats GPTQ 3-bit on ARC-easy for 560M (45.44 vs 39.14) and 1.1B (46.87 vs 41.79), and both RTN values exceed FP16 (41.71, 45.41) (Table 18, p.16). Suggests noise near chance level on these tasks.
- BLOOM-1.1B has a worse FP16 PTB perplexity (57.96) than BLOOM-560M (43.69) (Table 10).
- OBQ at 3-bit on OPT-125M is much worse than GPTQ: 69.32 vs 53.85 (Table 8).

## Internal inconsistencies noticed in the PDF

- OPT-175B GPTQ 3-bit PTB: 12.68 in Table 5 (p.8) vs 12.86 in Table 9 (p.14).
- OPT-125M FP baseline: 27.65 in Table 3 vs 27.66 in Table 8.
- Table 17 (p.15): OPT-1.3B GPTQ 4-bit ARC-easy 59.97 vs full 50.93; likely a typo, cannot be resolved from the PDF.
- p.7 text says GPTQ 4-bit models reach "≤ 0.25 lower perplexity" than full precision; the tables show higher perplexity by up to 0.25.
- p.7 says 3-bit loses "0.3 - 0.6 points"; BLOOM PTB loses 0.98 (14.59 -> 15.57, Table 5), which the hedge "on most tasks" covers.
- PIQA is cited to Tata & Patel 2003, a protein-query algebra paper (p.8, p.12); a citation error.

## Contradictions with other work stated by the paper

- Against ZeroQuant, LLM.int8(), nuQmm: careful granularity choice plus RTN is insufficient below 8 bits; a complex second-order quantizer is feasible at 175B scale (p.3).
- Against OBQ: greedy ordering is not needed; a fixed arbitrary order is about as good on large layers, and GPTQ beats OBQ at 3-bit on language models (p.4, p.6, Table 8).
- Against LLM.int8(): that method keeps FP16 runtime, whereas GPTQ kernels give 3.24x-4.53x latency reduction; compression rate claimed 2.5x higher (p.8, p.13).
- ZeroQuant-LKD: 3 hours for 1.3B vs about 4 hours for 175B here (p.3, p.6).

## Limitations and open questions

Stated by the authors (p.2, p.9, p.10): no speedup for the actual multiplications (no hardware support for mixed FP16 x INT4 operands); no activation quantization; study limited to generative tasks; effects on secondary measures such as bias not studied.

Open from this reading:
- No calibration ablation of any kind (sample count, length, dataset, seed) and no variance.
- No ablation isolating the gain from quantized-input propagation, from dampening value, from block size, or from column order.
- 2-bit results exist only with grouping and only at 175B scale; behaviour of small and medium models at 2-bit is unknown.
- OPT-66B anomaly explained by a footnote hypothesis (dead units) without supporting data.
- Per-layer objective with no handling of cross-layer error beyond sequential inputs.
- Only OPT and BLOOM families; no other architectures.
