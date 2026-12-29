# First-Order Error Matters: Accurate Compensation for Quantized Large Language Models (FOEM)

- **PDF**: `ptq/inbox/pdf/FirstOrderError.pdf` (text read from `ptq/inbox/text/FirstOrderError.txt`, page-marked)
- **Title on page 1**: "First-Order Error Matters: Accurate Compensation for Quantized Large Language Models" -- matches the filename.
- **Authors (p.1)**: Xingyu Zheng (1,2,*), Haotong Qin (3,*), Yuye Li (4), Haoran Chu (2), Jiakai Wang (5), Jinyang Guo (1,6), Michele Magno (3), Xianglong Liu (1,2,corresponding). * = equal contribution.
- **Affiliations (p.1)**: 1 State Key Laboratory of Complex & Critical Software Environment, Beihang University; 2 School of Computer Science and Engineering, Beihang University; 3 ETH Zurich; 4 Xidian University; 5 Zhongguancun Laboratory; 6 School of Artificial Intelligence, Beihang University.
- **Venue / date / id (p.1)**: arXiv:2507.11017v2 [cs.LG], 14 Nov 2025. Copyright line: "Copyright (c) 2026, Association for the Advancement of Artificial Intelligence" (i.e. AAAI 2026 formatting; the PDF does not print the words "AAAI 2026" as a venue line).
- **Code (p.1)**: https://github.com/Xingyu-Zheng/FOEM

## Read coverage

- 9 PDF pages total (page count confirmed with pypdf). Pages 1-7 main text, read in full. Pages 8-9 acknowledgments + references, read.
- **There is no appendix in this PDF version (v2).** Nothing was skipped.
- Figure 1 (p.2) is a pipeline diagram; only its extracted labels were read, not the image.
- Extraction caveat: the paper distinguishes latent (compensated) weights from full-precision weights by typeface (bold W vs blackboard-bold W). The text extraction collapses both to "W", so Eqs. 15-19 and Algorithm 1 print as e.g. "W - W". Which glyph is which was reconstructed from the surrounding prose and Figure 1 labels; the assignment below is my reading, not a literal transcription. Tables extracted cleanly (one cell per line), numbers below are as extracted.

## Core problem

GPTQ-family compensation (OBD -> OBS -> OBC -> GPTQ) drops the first-order term of the Taylor expansion of the layer output error, on the grounds that the pretrained model sits at a local optimum. The paper argues (Sec. 3.2, p.3) that this is only true for the *original* weights: after earlier columns are quantized, the remaining columns have been shifted by successive compensation updates, so the latent weights are no longer at the optimum and have non-negligible gradient. FOEM keeps the first-order term and gives a closed-form correction that costs essentially nothing on top of GPTQ.

Note: the paper asserts the accumulated deviation "can lead to non-negligible gradients" but shows no direct measurement of gradient norm or of latent-vs-FP deviation per column. Evidence is end-task only.

## Mathematics

Notation (mine, to undo the extraction collapse): $\mathbf{W}$ = current latent (compensated) weights, $\mathbb{W}$ = original full-precision weights, $w_q$ = latent column $q$, $\mathbb{w}_q$ = FP column $q$, $\hat w_q$ = quantized column $q$. Row-vector convention as in the paper.

**Background (Sec. 3.1, pp.2-3).**

- OBD Taylor expansion, Eq. (1): $\delta E = \left(\frac{\partial E}{\partial w}\right)\delta w^\top + \tfrac12 \delta w H \delta w^\top + O(\|\delta w\|^3)$.
- OBS, Eq. (2)-(4): $\min_q \min_{\delta w} \tfrac12 \delta w H \delta w^\top$ s.t. $e_q\delta w^\top + w_q = 0$, giving $\delta w = -\frac{w_q}{[H^{-1}]_{qq}}[H^{-1}]_{q,:}$.
- OBC, Eq. (5)-(7): row-wise objective $\sum_i \|W_{i,:}X - \hat W_{i,:}X\|_2^2$, $H = 2XX^\top$, inverse-Hessian downdate Eq. (6), quantization update $\delta w = -\frac{w_q-\hat w_q}{[H^{-1}]_{qq}}[H^{-1}]_{q,:}$.
- GPTQ, Eq. (8): with $H^{-1} = LL^\top$, $T = L^\top$: $\delta w = -\frac{w_q-\hat w_q}{T_{qq}}T_{q,q:}$.

**FOEM derivation (Sec. 3.2, pp.3-4).** Keep the gradient $g = \partial E/\partial w$ at the current latent weights:

$$\delta E = g\,\delta w^\top + \tfrac12\,\delta w H \delta w^\top \quad (9)$$

$$\min_{\delta w}\; g\,\delta w^\top + \tfrac12\,\delta w H\delta w^\top \quad \text{s.t.}\quad e_q\delta w^\top + w_q - \hat w_q = 0 \quad (10)$$

Lagrangian (11): $\mathcal L = g\delta w^\top + \tfrac12\delta w H\delta w^\top + \lambda(e_q\delta w^\top + w_q - \hat w_q)$.

Stationarity (12): $g + \delta w H + \lambda e_q = 0 \Rightarrow \delta w = -(g + \lambda e_q)H^{-1}$.

Plug into the constraint (step not written out in the paper; my derivation, it reproduces Eq. 13): $-gH^{-1}e_q^\top - \lambda[H^{-1}]_{qq} = -(w_q - \hat w_q)$, so
$\lambda = \dfrac{(w_q-\hat w_q) - gH^{-1}e_q^\top}{[H^{-1}]_{qq}}$, hence

$$\delta w = -\frac{w_q - \hat w_q - gH^{-1}e_q^\top}{[H^{-1}]_{qq}}[H^{-1}]_{q,:} - gH^{-1} \quad (13)$$

Cholesky form (14): replace $[H^{-1}]_{q,:}/[H^{-1}]_{qq}$ by $T_{q,q:}/T_{qq}$.

**Gradient approximation (Sec. 3.3, p.4).** First-order expansion of the gradient around the FP weights:

$$g(\mathbf W) \approx g(\mathbb W) + (\mathbf W - \mathbb W)H \quad (15),\qquad g(\mathbb W)\approx 0 \quad (16)\;\Rightarrow\; g(\mathbf W)\approx(\mathbf W-\mathbb W)H \quad (17)$$

With an empirical damping factor $\beta$ (default 0.1):

$$g = \beta(\mathbf W - \mathbb W)H \quad (18)$$

Substituting (18) into (14), $gH^{-1} = \beta(\mathbf W - \mathbb W)$ and $H$, $H^{-1}$ cancel:

$$\delta w = -\frac{(w_q-\hat w_q) - \beta(w_q - \mathbb w_q)}{T_{qq}}\,T_{q,q:} \;-\; \beta(\mathbf W - \mathbb W) \quad (19)$$

So versus GPTQ there are exactly two changes: (a) the propagated error for column $q$ is reduced by $\beta$ times that column's accumulated drift from FP; (b) the remaining latent weights are pulled back toward FP by a fraction $\beta$.

Reader observations (not in the paper):
- For a quadratic layer loss the "approximation" (17) is exact given (16); the only real assumption is $g(\mathbb W)=0$ *for the layer-wise proxy loss with the current (already quantized-upstream) inputs*, which is trivially true for the proxy $\|\mathbb W X - \mathbf W X\|^2$ and says nothing about the task loss. So "first-order term" here is the gradient of the same layer-wise reconstruction objective GPTQ already uses, evaluated at the drifted point, not a task-loss gradient.
- With $\beta = 1$ the second term resets the remaining latent weights to FP, i.e. cancels all earlier compensation. The exact first-order-inclusive solution therefore looks degenerate, and $\beta$ is doing the real work as an interpolation between GPTQ ($\beta=0$) and "undo compensation" ($\beta=1$). Table 6 (p.7) is consistent with that: $\beta=1.0$ is worse than GPTQ. The paper explains the need for $\beta$ only as "large gradients ... amplify approximation errors" (p.4).
- Eq. (13)-(14) uses the full $gH^{-1}$ while GPTQ's Cholesky trick corresponds to the inverse Hessian of the *remaining* sub-block; the paper does not discuss whether $gH^{-1}=\beta(\mathbf W-\mathbb W)$ should use the full or the downdated inverse.

## Algorithm (Algorithm 1, p.3), pseudocode

```
Input: FP weight Wfp (m x n), calibration input X, block size B
H  <- X X^T
L  <- InverseCholesky(H + lambda*I)          # same factor GPTQ uses
W  <- Wfp                                     # latent weights
Q  <- 0 (m x n);  E <- 0 (m x B)
for i = 0, B, 2B, ...:
    for j = i .. i+B-1:
        Q[:, j]   <- quant(W[:, j])
        E[:, j-i] <- ( (W[:, j] - Q[:, j]) - beta*(W[:, j] - Wfp[:, j]) ) / L[j, j]
        W[:, j:(i+B)] <- W[:, j:(i+B)] - E[:, j-i] * L[j, j:(i+B)]^T
                                        - beta*(W[:, j:(i+B)] - Wfp[:, j:(i+B)])   # see caveat
    W[:, (i+B):] <- W[:, (i+B):] - E * L[i:(i+B), (i+B):]^T      # lazy block update
return Q
```

Caveat: in the extracted Algorithm 1 the last term of the in-block update prints as "-beta(W:,j - W:,j)", i.e. indexed by column j only, while Eq. (19) writes "-beta(W - W)" over the remaining columns. The slice I wrote for the pull-back term is my reconstruction from Eq. (19); check the released code before relying on it. Also unclear from the algorithm: whether the pull-back term is applied to columns beyond the current lazy block (the printed lazy update line carries only the E*L term).

## Calibration setup (Sec. 4, p.5)

- 128 randomly sampled sequences from C4, sequence length 2048.
- Weight-only quantization uses group size 128.
- Weight-activation setting: W4A4KV4 with the pre-learned rotation matrices published by SpinQuant, used as released, no further tuning (pp.5-6).
- $\beta = 0.1$ everywhere. GPTAQ's coefficient $\alpha$ set to 0.2 "following ... their official code repository" (the paper says the GPTAQ paper mentions but does not specify it).
- Each method/dataset run three times with different predetermined seeds for data sampling; averages reported. **No standard deviations are reported anywhere.**
- Hardware: single NVIDIA A800-80GB for calibration; 2x A800 to evaluate the 70B model.
- **Calibration sensitivity: none studied.** No variation of calibration dataset, sample count, or sequence length. The only sensitivity study is over $\beta$ (Table 6, Table 7). The 3-seed averaging is the only acknowledgment of sampling variance, and without spreads it cannot be used to judge significance.

## Empirical numbers

Columns: Wiki2 PPL, C4 PPL, 0-shot avg (PiQA, ARC-E, ARC-C, HellaSwag, WinoGrande, BoolQ), 5-shot MMLU.

### Table 1 (p.4) -- Llama-2 weight-only

| Model | Method | W | Wiki2 | C4 | 0-shot Avg | MMLU |
|---|---|---|---|---|---|---|
| Llama2-7B | FP16 | 16 | 5.48 | 6.90 | 66.9 | 45.8 |
| | RTN | 4 | 5.72 | 7.20 | 66.4 | 44.6 |
| | GPTQ | 4 | 5.61 | 7.06 | 66.8 | 45.0 |
| | GPTAQ | 4 | 5.61 | 7.05 | 66.1 | 44.3 |
| | FOEM | 4 | 5.61 | 7.05 | 66.6 | 45.5 |
| | RTN | 3 | 6.92 | 8.66 | 62.7 | 36.1 |
| | GPTQ | 3 | 6.38 | 7.85 | 63.5 | 40.3 |
| | GPTAQ | 3 | 6.41 | 7.93 | 64.0 | 35.1 |
| | FOEM | 3 | 6.27 | 7.81 | 64.5 | 42.0 |
| Llama2-13B | FP16 | 16 | 4.89 | 6.41 | 69.9 | 55.2 |
| | RTN | 4 | 5.03 | 6.58 | 69.5 | 53.6 |
| | GPTQ | 4 | 5.00 | 6.50 | 69.5 | 54.9 |
| | GPTAQ | 4 | 4.99 | 6.50 | 69.5 | 55.2 |
| | FOEM | 4 | 4.99 | 6.50 | 69.7 | 55.5 |
| | RTN | 3 | 5.61 | 7.21 | 66.7 | 49.0 |
| | GPTQ | 3 | 5.42 | 6.94 | 67.5 | 51.7 |
| | GPTAQ | 3 | 5.42 | 6.94 | 67.8 | 51.5 |
| | FOEM | 3 | 5.42 | 6.93 | 68.1 | 51.8 |

### Table 2 (p.5) -- Llama-3 weight-only

| Model | Method | W | Wiki2 | C4 | 0-shot Avg | MMLU |
|---|---|---|---|---|---|---|
| Llama3-8B | FP16 | 16 | 6.13 | 9.61 | 70.7 | 64.9 |
| | RTN | 4 | 6.57 | 10.15 | 69.8 | 63.0 |
| | GPTQ | 4 | 6.54 | 10.13 | 69.6 | 63.2 |
| | GPTAQ | 4 | 6.61 | 10.21 | 69.8 | 62.9 |
| | FOEM | 4 | 6.54 | 10.13 | 70.0 | 63.2 |
| | RTN | 3 | 13.10 | 20.50 | 57.2 | 38.9 |
| | GPTQ | 3 | 9.86 | 12.94 | 64.4 | 55.4 |
| | GPTAQ | 3 | 8.92 | 12.82 | 63.3 | 53.8 |
| | FOEM | 3 | 8.32 | 12.37 | 65.5 | 56.1 |
| Llama3.2-1B | FP16 | 16 | 9.75 | 13.90 | 57.2 | 30.9 |
| | RTN | 4 | 11.92 | 17.33 | 54.0 | 28.1 |
| | GPTQ | 4 | 10.69 | 15.04 | 55.9 | 28.5 |
| | GPTAQ | 4 | 10.62 | 15.10 | 56.5 | 28.6 |
| | FOEM | 4 | 10.58 | 15.02 | 56.2 | 29.0 |
| | RTN | 3 | 56.41 | 74.73 | 44.3 | 25.5 |
| | GPTQ | 3 | 16.23 | 20.93 | 51.5 | 25.6 |
| | GPTAQ | 3 | 15.40 | 20.46 | 51.2 | 26.1 |
| | FOEM | 3 | 15.11 | 20.48 | 51.5 | 26.9 |
| Llama3.2-3B | FP16 | 16 | 7.81 | 11.30 | 65.1 | 56.5 |
| | RTN | 4 | 8.69 | 12.74 | 64.2 | 51.9 |
| | GPTQ | 4 | 9.32 | 11.99 | 64.7 | 54.2 |
| | GPTAQ | 4 | 8.66 | 12.02 | 64.7 | 53.9 |
| | FOEM | 4 | 8.67 | 11.98 | 64.8 | 54.4 |
| | RTN | 3 | 18.43 | 25.38 | 53.0 | 29.8 |
| | GPTQ | 3 | 16.51 | 14.90 | 58.4 | 43.5 |
| | GPTAQ | 3 | 14.79 | 15.03 | 58.7 | 44.4 |
| | FOEM | 3 | 14.16 | 14.87 | 59.1 | 46.7 |

Oddities in Table 2 as printed: Llama3.2-3B 4-bit GPTQ Wiki2 (9.32) is worse than RTN (8.69); Llama3.2-3B 3-bit Wiki2 values (14-16.5) are close to or above the C4 values (~14.9-15.0), unlike every other model where Wiki2 < C4. The paper does not comment.

### Table 3 (p.6) -- other models, 3-bit weight-only

| Model | Method | Wiki2 | C4 | 0-shot Avg | MMLU |
|---|---|---|---|---|---|
| Qwen3-8B | FP16 | 7.00 | 10.43 | 71.3 | 76.7 |
| | RTN | 11.14 | 14.61 | 66.0 | 67.3 |
| | GPTQ | 8.32 | 11.55 | 68.0 | 67.3 |
| | GPTAQ | 8.20 | 11.54 | 66.5 | 69.6 |
| | FOEM | 8.17 | 11.52 | 68.2 | 69.7 |
| Phi-1.5B | FP16 | 21.84 | 20.42 | 65.6 | 42.8 |
| | RTN | 27.20 | 23.80 | 62.5 | 36.5 |
| | GPTQ | 23.93 | 21.80 | 63.3 | 39.5 |
| | GPTAQ | 24.10 | 21.97 | 63.0 | 39.9 |
| | FOEM | 23.89 | 21.72 | 63.7 | 40.1 |
| Mistral-7B | FP16 | 5.26 | 7.55 | 71.8 | 62.4 |
| | RTN | 6.70 | 9.03 | 67.2 | 53.0 |
| | GPTQ | 6.04 | 8.86 | 69.6 | 55.3 |
| | GPTAQ | 6.05 | 8.85 | 69.8 | 54.5 |
| | FOEM | 6.03 | 8.85 | 70.0 | 55.5 |

### Table 4 (p.6) -- W4A4KV4 on top of SpinQuant

| Model | Method | Wiki2 | C4 | 0-shot Avg | MMLU |
|---|---|---|---|---|---|
| Llama2-7B | FP16 | 5.48 | 6.90 | 66.9 | 45.8 |
| | GPTQ | 6.69 | 8.52 | 62.4 | 35.9 |
| | GPTAQ | 6.66 | 8.38 | 62.3 | 36.5 |
| | FOEM | 6.55 | 8.29 | 62.6 | 36.9 |
| Llama2-13B | FP16 | 4.89 | 6.41 | 69.9 | 55.2 |
| | GPTQ | 5.67 | 7.43 | 66.7 | 47.5 |
| | GPTAQ | 5.68 | 7.38 | 66.6 | 47.5 |
| | FOEM | 5.62 | 7.36 | 66.7 | 47.5 |
| Llama3-8B | FP16 | 6.13 | 9.61 | 70.7 | 64.9 |
| | GPTQ | 8.55 | 13.24 | 64.1 | 49.6 |
| | GPTAQ | 8.50 | 13.13 | 64.1 | 50.4 |
| | FOEM | 8.35 | 12.94 | 64.3 | 50.5 |

### Table 5 (p.6) -- Llama3-70B, 3-bit weight-only

| Method | Wiki2 | C4 | 0-shot Avg |
|---|---|---|---|
| FP16 | 2.86 | 7.31 | 76.9 |
| GPTQ | 5.37 | 9.31 | 73.9 |
| GPTAQ | 5.41 | 9.26 | 74.0 |
| FOEM | 5.36 | 9.21 | 74.1 |

No MMLU and no 4-bit row for 70B.

### Table 6 (p.7) -- beta sensitivity, Llama3-8B (rows match the 3-bit weight-only numbers of Table 2; the caption does not state the bit-width)

| beta | Wiki2 | C4 | 0-shot Avg |
|---|---|---|---|
| GPTQ (-) | 9.86 | 12.94 | 64.4 |
| 0.1 | 8.32 | 12.37 | 65.5 |
| 0.2 | 8.87 | 12.90 | 65.7 |
| 0.3 | 8.43 | 12.88 | 65.8 |
| 0.4 | 8.59 | 12.60 | 64.5 |
| 0.5 | 8.52 | 12.51 | 64.9 |
| 0.6 | 9.67 | 12.72 | 64.6 |
| 0.7 | 9.79 | 12.80 | 64.2 |
| 0.8 | 10.09 | 13.09 | 61.5 |
| 0.9 | 9.63 | 13.26 | 62.3 |
| 1.0 | 10.37 | 14.41 | 61.5 |

Non-monotone and noisy (0.2 is worse than both 0.1 and 0.3 on Wiki2 by ~0.5 PPL; 0.9 better than 0.8 on Wiki2). That jitter is a rough indication of the run-to-run noise floor at 3 bits on this model, and it is comparable to several of the headline gaps. Beyond beta 0.8 FOEM is worse than GPTQ.

### Table 7 (p.7) -- Mamba-1.4B, W3A16, Wiki2 PPL

GPTAQ 14.10; FOEM beta 0.1: 13.91; beta 0.2: 14.06; beta 0.3: 14.25 (worse than GPTAQ). No GPTQ or FP row.

### Table 8 (p.7) -- quantization time, Llama3-8B (text says weight-activation; Wiki2 values equal Table 4's W4A4KV4)

GPTQ 825.50 s / 8.55; GPTAQ 1112.20 s / 8.50; FOEM 828.90 s / 8.35.

### Table 9 (p.7) -- vLLM inference, Llama3-8B W4A16

FP: 184.11 input tok/s, 470.11 output tok/s. FOEM: 250.26 / 616.01. (This is a property of 4-bit deployment, not of FOEM; no GPTQ row.)

## 2 / 3 / 4 bits

- **2-bit: not evaluated anywhere in the paper.**
- **4-bit weight-only**: FOEM is essentially tied with GPTQ on perplexity. Llama2-7B 5.61 vs 5.61 Wiki2; Llama2-13B 4.99 vs 5.00; Llama3-8B 6.54 vs 6.54 and C4 10.13 vs 10.13 (Tables 1-2). Differences show up only in 0-shot/MMLU at the 0.2-0.5 point level, with no error bars. The one large 4-bit gap (Llama3.2-3B Wiki2 8.67 vs GPTQ 9.32) is against a GPTQ number that is itself worse than RTN.
- **3-bit weight-only**: gains are model dependent. Large on Llama3-8B (Wiki2 9.86 -> 8.32 vs GPTQ; 8.92 -> 8.32 vs GPTAQ; MMLU 55.4 / 53.8 -> 56.1) and Llama3.2-3B (16.51 / 14.79 -> 14.16; MMLU 43.5 / 44.4 -> 46.7). Small on Llama2-7B (6.38 -> 6.27). Nil on Llama2-13B (5.42 = 5.42), Mistral-7B (6.04 -> 6.03), Llama3-70B (5.37 -> 5.36), Phi-1.5 (23.93 -> 23.89).
- **W4A4KV4 (SpinQuant)**: 0.05-0.20 Wiki2 PPL over GPTQ (Table 4); 0-shot and MMLU within 0.2-1.0 points; Llama2-13B MMLU identical (47.5) for all three methods.
- Pattern: the correction matters where GPTQ compensation is large (lower bit-width, Llama-3 family) and vanishes where compensation is small. Consistent with the drift story, but equally consistent with beta acting as a regularizer against over-compensation.

## Cross-layer / cross-block error and propagation

- FOEM is purely **intra-layer, cross-column**: the "accumulated first-order deviation" is the drift of not-yet-quantized columns inside one linear layer caused by earlier columns' compensation. The paper has no analysis of error propagating across layers or blocks.
- The cross-layer baseline is GPTAQ (GPTQv2, asymmetric calibration, arXiv 2504.02692), which is compared but not combined with FOEM. No FOEM + GPTAQ experiment.
- GPTAQ is frequently no better or worse than GPTQ in these tables (e.g. Llama3-8B 4-bit 6.61 vs 6.54; Llama2-7B 3-bit MMLU 35.1 vs 40.3; Llama3-8B 3-bit 0-shot 63.3 vs 64.4), using alpha = 0.2 from the GPTAQ repo. Useful as an independent data point on how robust asymmetric calibration is, with the caveat that it is a competitor's reproduction.
- The pull-back-toward-FP term limits how far a layer's latent weights wander, which indirectly bounds the layer output perturbation fed to later layers; the paper does not make or test this argument.

## Compute cost

- Extra work vs GPTQ is a weight difference per column; no additional matrix multiplications, no backprop, no extra Hessian (Sec. 3.3 p.5, Sec. 4.2 p.7).
- Table 8: 828.90 s vs 825.50 s (GPTQ) vs 1112.20 s (GPTAQ) on Llama3-8B, single A800-80GB.
- Memory: needs the original FP weight matrix of the layer kept alongside the latent copy (implied by Algorithm 1; not discussed).

## Hidden assumptions and implementation details

- $g(\mathbb W)\approx 0$ (Eq. 16) is asserted via "pretrained to optimality". For the layer-wise proxy loss it holds by construction; for the task loss it is the same assumption the paper criticises in prior work.
- $\beta$ is an empirical damping factor with no derivation; the theoretically derived solution corresponds to $\beta=1$, which Table 6 shows is worse than GPTQ.
- Default $\beta=0.1$ is the Wiki2/C4 optimum in Table 6 but 0.2-0.3 give higher 0-shot averages; the paper says tuning beta "can further enhance" results (p.7).
- GPTQ machinery (damping $\lambda I$, lazy block updates, Cholesky) is unchanged. Group size 128 for weight-only. Quantizer details (symmetric/asymmetric, clipping/MSE range search, act-order) are not stated.
- SpinQuant rotations are the released ones, not re-learned.

## Buried findings

No appendix, so nothing is buried there. Items easy to miss in the main text:
- Table 6: beta >= 0.8 is worse than plain GPTQ; the curve is non-monotone.
- Table 7: on Mamba, beta = 0.3 is already worse than GPTAQ; the usable beta range is architecture dependent.
- Table 5: on Llama3-70B all three methods are within 0.05 Wiki2 PPL and 0.2 points 0-shot.
- GPTAQ's alpha is unspecified in its paper per these authors, and was taken from the code (p.5).

## Contradictions and inconsistencies

Stated by the paper against other work:
- Against OBD/OBS/OBC/GPTQ: the first-order term is not negligible during progressive compensation (abstract, Sec. 3.2).
- Agreement, not contradiction, with GPTAQ: a properly chosen stabilization coefficient is needed for consistently positive effect (p.7).

Internal inconsistencies I noticed (reader's checks):
- Abstract/conclusion: "reduces the perplexity of Llama3-8B by 17.3%" at 3-bit. From Table 2, GPTQ 9.86 -> FOEM 8.32 is a 15.6% reduction of Wiki2 PPL (my arithmetic); vs GPTAQ 8.92 -> 8.32 is 6.7%. The intro instead says "reduces perplexity loss by up to 17.3%". I could not reproduce 17.3% from the printed tables under either reading.
- p.7 text: "On W3A16 quantization for Llama3-8B, it reduces ppl by approximately 0.2" -- the 0.2 figure matches W4A4KV4 (Table 4: 8.55 -> 8.35), not W3A16 (gap 0.60-1.54).
- Conclusion says the method works by "eliminating the need for calibration data"; the method uses 128 C4 sequences for the Hessian exactly as GPTQ does.
- p.6: "In the ... 4-bit setting, FOEM consistently matches or surpasses full-precision performance" -- tables show this only for Llama2-13B MMLU (55.5 vs 55.2); elsewhere 4-bit FOEM is below FP.
- p.6: "FOEM is the only method capable of maintaining MMLU accuracy above 40" on Phi-1.5: 40.1 vs GPTAQ 39.9, a 0.2-point margin with no variance reported.
- Phi and Mamba are both cited as (Gu and Dao 2024) on p.6-7; the reference list has Phi-1.5 under Li et al. 2023.
- The reference list has GPTAQ and GPTQv2 as two entries (Li et al. 2025a/b) with the same arXiv id 2504.02692.

## Limitations and open questions

- No 2-bit results; no sub-3-bit or mixed-precision results.
- No calibration-sensitivity study (dataset, sample count, sequence length); no variance/std despite 3 seeds.
- No direct evidence for the mechanism: no plot of latent-vs-FP drift per column, gradient norm, or layer-wise reconstruction error with and without the correction.
- No ablation separating the two added terms in Eq. (19) (error-term correction vs pull-back).
- Is FOEM distinguishable from simply shrinking GPTQ's compensation (a damped/partial update) or from stronger Hessian damping? Not tested.
- Interaction with cross-layer methods (GPTAQ asymmetric calibration) untested; whether the two corrections are additive is open.
- Beta is global; a per-layer or per-column beta, or one tied to bit-width, is not explored.
- Gains concentrate on Llama-3 at 3-bit, where the GPTQ baseline is weakest; unclear whether a better-tuned GPTQ baseline (act-order, clipping search) would absorb them. [FROM MEMORY: act-order and MSE clipping are common GPTQ options in public implementations; the paper does not say whether they were on.]
