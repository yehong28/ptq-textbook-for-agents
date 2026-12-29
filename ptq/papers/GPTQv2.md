# GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration

**File:** `ptq/inbox/pdf/GPTQv2.pdf`

**Title check (p.1):** The printed title is "GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration". The string "GPTQv2" does not appear anywhere in the PDF text. [FROM MEMORY] Earlier arXiv versions of this paper and its code repository used the name "GPTQv2"; this PDF is v3, which uses "GPTAQ" throughout. So it is the expected paper under a renamed title, not a different paper.

- **Authors (p.1):** Yuhang Li, Ruokai Yin, Donghyun Lee, Shiting Xiao, Priyadarshini Panda
- **Affiliation (p.1):** Department of Electrical Engineering, Yale University. Correspondence: Yuhang Li.
- **Venue (p.1):** Proceedings of the 42nd International Conference on Machine Learning (ICML), Vancouver, PMLR 267, 2025.
- **arXiv id (p.1 margin):** arXiv:2504.02692v3 [cs.LG], 13 May 2025.
- **Code:** "available at Github" (p.1); the URL is not in the extracted text.

## Read coverage

- 17 pages, all read in full from a pypdf text extraction (no page-marked text existed in `inbox/text/`).
- Main text pp.1-9, references pp.10-12 (skimmed as a list), Appendix A (A.1-A.3) pp.13-15, Appendix B pp.15-16, Appendix C pp.16-17.
- Not read: figure graphics. Fig. 2 (p.3) and Fig. 4 (p.9) extracted as axis ticks only, so I have their captions and the text's description, not the plotted values. Fig. 3 (p.4) is a schematic; only labels extracted.
- Equations extracted with flattened sub/superscripts; the LaTeX below is my reconstruction from the garbled text plus the appendix derivation, checked for internal consistency. Tables 1-9 extracted cleanly enough to read row by row, except that some rows in Table 3 are merged onto one line (AWQ and GPTQ rows); values were separable.

## Core problem

GPTQ/OBQ calibrate each layer "symmetrically": the layer objective is $\|\hat{w}X - wX\|_F^2$, where $X$ is the input produced by the already-quantized preceding layers. The target $wX$ is therefore itself computed from a drifted input. The paper argues the target should be the full-precision model's output $w\tilde{X}$, with $\tilde{X}$ the FP model's input to that layer ("asymmetric calibration", Fig. 1, p.1; Sec. 4, p.3). The deviation $\tilde X - X$ "can come from both activation quantization and weight quantization in previous layers" and accumulates with depth (p.3).

## Mathematics

Notation (Sec. 3.1, p.2): row-vector convention. $w \in \mathbb{R}^{1\times n}$ is one output channel, $X \in \mathbb{R}^{n\times k}$ the layer input ($n$ input neurons, $k$ = tokens x calibration samples), $H = XX^\top$, negative index = row/col removed.

**GPTQ/OBQ baseline** (Eq. 1-3, pp.2-3):

$$\min_{\Delta w}\|(w+\Delta w)X - wX\|_F^2,\quad \Delta w = \hat w - w$$

$$\Delta w = \frac{\hat w_q - w_q}{H^{-1}_{qq}}\,H^{-1}_{q,:},\qquad H^{-1}_{-q} = H^{-1} - \frac{H^{-1}_{:,q}H^{-1}_{q,:}}{H^{-1}_{qq}}$$

**Asymmetric objective** (Eq. 4-5, p.3):

$$\min_{\Delta w}\|(w+\Delta w)X - w\tilde X\|_F^2 \;=\; \min_{\Delta w}\|\Delta w X - r\|_F^2,\qquad r = w\tilde X - wX$$

**Derivation (Sec. 4.1 p.3, App. A.1 pp.13-14).** Constrain coordinate $q$ to its quantized value: $\Delta w e_q^\top + w_q - \hat w_q = 0$. Lagrangian (Eq. 7):

$$L = \|\Delta w X - r\|_F^2 + \lambda(\Delta w e_q^\top + w_q - \hat w_q)$$

Stationarity (Eq. 8/19): $2\Delta w H - 2rX^\top + \lambda e_q = 0$, so (Eq. 21)

$$\Delta w = -\tfrac{\lambda}{2}H^{-1}_{q,:} + rX^\top H^{-1}$$

Plugging into the constraint (Eq. 22-23):

$$\lambda = 2\left(\frac{w_q-\hat w_q}{H^{-1}_{qq}} + \frac{rX^\top H^{-1}_{:,q}}{H^{-1}_{qq}}\right)$$

Substituting back and collecting the $rX^\top$ terms gives exactly the Gaussian-eliminated inverse Hessian (Eq. 24, Eq. 9):

$$\boxed{\Delta w = \frac{\hat w_q - w_q}{H^{-1}_{qq}}H^{-1}_{q,:} \;+\; rX^\top H^{-1}_{-q}}$$

First term = GPTQ. Second term = least-squares correction of the residual $r$ over the remaining free coordinates. Loss for choosing $q$ (Eq. 10/30), using $H^{-1}_{-q}H = I - \frac{1}{H^{-1}_{qq}}H^{-1}e_q^\top e_q$ and $e_qH^{-1}_{-q}=0$ (Eq. 27-29):

$$L_q = \frac{(\hat w_q - w_q)^2}{H^{-1}_{qq}} + rr^\top - rX^\top H^{-1}_{-q}Xr^\top - \frac{2(\hat w_q-w_q)}{H^{-1}_{qq}}\,rX^\top H^{-1}_{:,q}$$

**Efficiency steps (Sec. 4.2, pp.4-5).**

1. *Arbitrary order.* Drop greedy $\arg\min_q L_q$; process columns left to right like GPTQ so all rows share one $H^{-1}_{-q}$ (Eq. 11): $\Delta W = \frac{\hat W_{:,q}-W_{:,q}}{H^{-1}_{qq}}H^{-1}_{q,:} + RX^\top H^{-1}_{-q}$, $R = W\tilde X - WX$.
2. *Residual decomposition.* Naively $R$ must be refreshed each step, $R_{new} = R_{-q} - \Delta W\,\Delta X_{-q}$ (Eq. 12), cost $O(mnk)$. Instead, with $\Delta X = \tilde X - X$, decompose per input neuron (Eq. 13): $R = W\Delta X = \sum_q W_{:,q}\Delta X_{q,:}$. At step $q$ only the $q$-th component is corrected (Eq. 14-15):

$$\Delta W_{:,q:} = \frac{\hat W_{:,q}-W_{:,q}}{\tilde H^{-1}_{qq}}\tilde H^{-1}_{q,:} + W_{:,q}\,\Delta X_{q,:}X^\top_{:,q:}\tilde H^{-1}_{-q}$$

   The row vector $P_{q,:} = \Delta X_{q,:}X^\top H^{-1}_{-q:}$ is independent of weight updates, so it is precomputed; the second term is the rank-1 product $W_{:,q}P_{q,:}$, $O(mn)$. No re-estimation of $R$ is needed "since $W_{:,q}$ is already updated by previous $\Delta W$" (p.5).
3. *Cholesky.* With $H^{-1} = LL^\top$, Lemma 4.1 (p.5, proof App. A.2 pp.14-15): $H^{-1}_{-q:} = L_{q+1:,q+1:}L^\top_{q+1:,q+1:}$. Hence $P_{q,:} = \Delta X_{q,:}X^\top L_{q+1:,q+1:}L^\top_{q+1:,q+1:}$ (Eq. 16), and Theorem 4.2 (p.5, proof App. A.3 p.15):

$$P = \big((\Delta X X^\top L)\odot M_U\big)L^\top$$

   with $M_U$ strictly upper-triangular ones. One line of code.
4. *Lazy batch updates* (Eq. 18, p.5), as in GPTQ, for both terms.

## Algorithm

Algorithm 1 (p.5), one layer:

```
H    <- X X^T ;  dXXT <- (X~ - X) X^T
L    <- InverseCholesky(H + lambda*I)          # damping 1% of mean diag (p.6)
P    <- ((dXXT @ L) * M_U) @ L^T               # new
Q <- 0 (m x n);  E <- 0 (m x B)
for i = 0, B, 2B, ...:
    for j = i .. i+B-1:
        Q[:,j]   <- quant(W[:,j])
        E[:,j-i] <- (W[:,j] - Q[:,j]) / L[j,j]
        W[:,j:i+B] <- W[:,j:i+B] - E[:,j-i] L^T[j,j:i+B]
                                 + W[:,j] P[j,j:i+B]            # new
    W[:,i+B:] <- W[:,i+B:] - E L^T[i:i+B, i+B:]
                           + W[:,i:i+B] P[i:i+B, i+B:]          # new
```

Algorithm 2 (p.16), whole model, per block $i$: load block on GPU; disable act-quant; $\tilde X \leftarrow \text{block}_i(\tilde X)$ storing the FP input of every layer; enable act-quant if AQ=True; for each layer $j$ in the block: forward the block on $X$ to capture that layer's (quantized-path) input, compute $H$ and $\Delta XX^\top$, drop the FP input, run Algorithm 1, quantize the layer; then $X \leftarrow \text{block}_i(X)$; move block to CPU. (The printed inner loop reads "for j = i, 2, ..., l-th layer", presumably a typo for j = 1.)

Two streams are carried: an FP stream $\tilde X$ propagated through unquantized blocks, and a quantized stream $X$. Only one copy of the block is on GPU (p.17).

## Experimental setup and calibration

- Default (Sec. 5.1, p.6): per-channel asymmetric weight quantization, per-token asymmetric activation quantization, activation clipping ratio 0.9 (following QuaRot), weight clipping range by MSE search, **128 calibration samples**.
- LLM W/A experiments (Sec. 5.3, p.6): **128 sequences of 2048 tokens from the WikiText-2 training set**. $k = 128\times2048$, stated to be 64x $n=4096$ for LLaMA2-7B (p.4).
- Weight-only 3-bit experiment (Table 3 caption, p.8): **128 examples from C4**; symmetric, group size 128, `act_order` on. Sequence length for this run is not stated.
- ViT (Sec. 5.2, p.6): 128 ImageNet training images, `act_order` on, damping 10% "for improved generalization".
- Damping for LLMs: 1% of mean Hessian diagonal (p.6).
- Order: GPTQ baseline quantizes weights then activations (W->A); GPTAQ quantizes activations first (A->W) so $\Delta X$ sees activation error (p.6, Sec. 5.5.2).
- LLM results use QuaRot (or SpinQuant official checkpoints) rotations before GPTQ/GPTAQ.

**Calibration sensitivity evidence: none.** No sweep over number of samples, sequence length, calibration dataset, or seed. No error bars or multiple runs are reported. The only related knobs touched are damping (1% vs 10%, not ablated) and the calibration source differing between Tables 1-2 (WikiText-2) and Table 3 (C4), which are not comparable because the quantizer format also differs.

## Empirical numbers

### Table 1 (p.6): WikiText-2 perplexity, W-A quantization, QuaRot base

| Precision | Method | L3-8B | L3-70B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|---|---|
| FP16 | - | 6.14 | 2.85 | 5.47 | 4.88 | 3.32 |
| W4A4 | QuaRot (RTN) | 9.91 | 46.6 | 7.98 | 5.93 | 4.03 |
| W4A4 | QuaRot+GPTQ | 7.80 | 9.44 | 6.00 | 5.30 | 3.71 |
| W4A4 | QuaRot+GPTAQ | 7.37 | 6.93 | 5.86 | 5.17 | 3.69 |
| W2A4 | QuaRot (RTN) | 6.0e5 | 3.9e4 | 7.7e3 | 5.6e3 | 1.5e3 |
| W2A4 | QuaRot+GPTQ | 102 | 444 | 32.6 | 15.5 | 6.68 |
| W2A4 | QuaRot+GPTAQ | 17.9 | 39.1 | 11.2 | 8.57 | 5.64 |

Also in Table 1 W4A4 (finetuning-based): OmniQuant 14.3/12.3/41.1, QLLM 11.8/9.09/7.00 (L2-7B/13B/70B); DuQuant 8.06 (L3-8B), 6.08/5.33/3.76.

ViT, ImageNet top-1 (Table 1 left, p.6): DeiT-S/DeiT-B FP 79.8/81.3. W4A4: PTQ4ViT 34.1/64.4, APQ-ViT 43.6/67.5, PD-Quant 64.9/60.1, RepQ-ViT 69.0/75.6, GPTQ 71.9/77.7, GPTAQ 72.8/78.4. W2A4: RepQ-ViT 0.23/0.30, GPTQ 38.4/61.0, GPTAQ 46.8/62.2.

### Table 2 (p.7): W4A4, GPU hours (one A100; "rotation + calibration"), Wiki2 ppl, 6-task zero-shot average

| Model | Method | GPU h | Wiki2 | Avg |
|---|---|---|---|---|
| L3-8B | FP16 | - | 6.44 | 74.3 |
| | QuaRot+GPTQ | 0+0.2 | 7.80 | 67.1 |
| | QuaRot+GPTAQ | 0+0.3 | 7.36 | 69.6 |
| | SpinQuant+GPTQ | 4.0+0.2 | 7.26 | 69.8 |
| | SpinQuant+GPTAQ | 4.0+0.3 | 7.19 | 71.3 |
| L3-70B | FP16 | - | 3.32 | 80.4 |
| | QuaRot+GPTQ | 0.1+1.8 | 9.44 | 62.4 |
| | QuaRot+GPTAQ | 0.1+2.7 | 6.94 | 69.1 |
| | SpinQuant+GPTQ | 28+1.8 | 6.14 | 73.9 |
| | SpinQuant+GPTAQ | 28+2.7 | 5.00 | 77.7 |
| L2-7B | FP16 | - | 5.47 | 70.5 |
| | DuQuant | 2.1 | 6.08 | 61.0 |
| | QuaRot+GPTQ | 0+0.2 | 6.00 | 67.2 |
| | QuaRot+GPTAQ | 0+0.3 | 5.85 | 68.1 |
| | SpinQuant+GPTQ | 3.3+0.2 | 5.90 | 67.1 |
| | SpinQuant+GPTAQ | 3.3+0.3 | 5.85 | 68.0 |
| L2-13B | FP16 | - | 4.88 | 73.3 |
| | QuaRot+GPTQ | 0+0.4 | 5.30 | 70.6 |
| | QuaRot+GPTAQ | 0+0.5 | 5.17 | 71.2 |
| | SpinQuant+GPTQ | 4.0+0.4 | 5.20 | 70.7 |
| | SpinQuant+GPTAQ | 4.0+0.5 | 5.19 | 71.5 |
| L2-70B | FP16 | - | 3.32 | 77.8 |
| | DuQuant | 15 | 3.76 | 68.8 |
| | QuaRot+GPTQ | 0.1+1.8 | 3.71 | 76.1 |
| | QuaRot+GPTAQ | 0.1+2.7 | 3.69 | 76.4 |
| | SpinQuant+GPTQ | 28+1.8 | 3.68 | 76.3 |
| | SpinQuant+GPTAQ | 28+2.7 | 3.67 | 76.4 |

Per-task columns (PiQA, Arc-E, Arc-C, HellaSwag, Winogrande, BoolQ) are in the table; OmniQuant and QLLM rows also present for LLaMA2 (e.g. L2-70B OmniQuant 41.1 ppl / 38.8 avg at 15 GPU h).

### Table 3 (p.8): 3-bit weight-only, per-group symmetric (g=128), C4 calibration

| Model | Method | Wiki2 | C4 | Avg (8 tasks) |
|---|---|---|---|---|
| L3-8B-Instruct | FP16 | 7.21 | 11.39 | 66.1 |
| | AWQ | 10.47 | 16.77 | 61.3 |
| | GPTQ | 9.04 | 14.01 | 62.5 |
| | GPTAQ | 8.86 | 13.84 | 63.8 |
| L2-7B | FP16 | 5.47 | 7.26 | 62.5 |
| | AWQ | 6.75 | 8.98 | 58.6 |
| | GPTQ | 6.88 | 14.02 | 57.8 |
| | GPTAQ | 6.59 | 8.39 | 59.1 |
| L2-13B | FP16 | 4.88 | 6.72 | 64.7 |
| | AWQ | 5.49 | 7.57 | 62.4 |
| | GPTQ | 5.42 | 7.36 | 63.1 |
| | GPTAQ | 5.41 | 7.33 | 63.8 |

The L2-7B GPTQ C4 perplexity of 14.02 is as printed; it is an outlier against Wiki2 6.88 and almost equals the L3-8B GPTQ C4 value 14.01 in the row above. The paper does not comment on it. Treat as possibly a transcription error in the paper.

### Table 4 (p.8): huge models, W4A4, single A100

| Method | EVA-02 (top-1) | L3.1-405B (Wiki2 ppl) |
|---|---|---|
| FP16 | 90.05 | 1.44 |
| RTN | 85.72 | 17.4 |
| GPTQ | 86.48 | 5.82 |
| GPTAQ | 88.30 | 3.48 |

### Table 5 (p.8): ablation of the two update terms, LLaMA3-8B W4A4, QuaRot

| Method | $\Delta W$ | Wiki2 | Avg |
|---|---|---|---|
| RTN | 0 | 9.91 | 65.5 |
| GPTQ | $E_{:,q}L^\top_{q,:}$ | 7.80 | 67.1 |
| GPTAQ' | $W_{:,q}P_{q,:}$ only | 7.97 | 69.0 |
| GPTAQ | both | 7.36 | 69.6 |

The residual-only term alone gives worse perplexity than GPTQ but 1.9 points better zero-shot average.

### Table 6 (p.9): activation/weight quantization order, W4A4

| Model | Method | Order | Wiki2 | Avg |
|---|---|---|---|---|
| L3-8B | GPTQ | W->A | 7.80 | 67.1 |
| | GPTAQ | W->A | 7.68 | 69.2 |
| | GPTQ | A->W | 7.78 | 68.6 |
| | GPTAQ | A->W | 7.36 | 69.6 |
| L2-7B | GPTQ | W->A | 6.00 | 67.2 |
| | GPTAQ | W->A | 5.95 | 67.7 |
| | GPTQ | A->W | 6.00 | 67.5 |
| | GPTAQ | A->W | 5.85 | 68.1 |

### Table 7 (App. B.1, p.16): weight-only, per-channel asymmetric, Wiki2 ppl, 2/3/4 bits

| Precision | Method | L3-8B | L3-70B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|---|---|
| FP16 | - | 6.14 | 2.85 | 5.47 | 4.88 | 3.32 |
| W4A16 | AWQ | 6.57 | 3.59 | 5.82 | 5.07 | 3.49 |
| | OmniQuant | - | - | 5.74 | 5.02 | 3.47 |
| | QuaRot (RTN) | 7.72 | 16.7 | 6.76 | 5.48 | 3.66 |
| | QuaRot+GPTQ | 6.54 | 3.55 | 5.60 | 5.00 | 3.41 |
| | QuaRot+GPTAQ | 6.46 | 3.35 | 5.54 | 4.96 | 3.40 |
| W3A16 | AWQ | 11.8 | 12.3 | 14.2 | 6.32 | 4.22 |
| | OmniQuant | - | - | 6.58 | 5.58 | 3.92 |
| | QuaRot (RTN) | 39.7 | 138 | 146 | 48.9 | 5.25 |
| | QuaRot+GPTQ | 7.59 | 5.37 | 6.08 | 5.37 | 3.72 |
| | QuaRot+GPTAQ | 7.25 | 4.70 | 5.86 | 5.20 | 3.66 |
| W2A16 | AWQ | 4.1e5 | 8.6e4 | 2.9e6 | 6.2e3 | 3.9e3 |
| | OmniQuant | - | - | 37.4 | 17.2 | 7.81 |
| | QuaRot (RTN) | 4.0e4 | 4.7e4 | 9.7e3 | 5.2e3 | 1.2e3 |
| | QuaRot+GPTQ | 23.2 | 18.5 | 20.7 | 10.9 | 5.60 |
| | QuaRot+GPTAQ | 13.4 | 10.7 | 9.02 | 7.72 | 5.18 |

## How results differ at 2, 3 and 4 bits

Weight-only, QuaRot base, GPTQ -> GPTAQ perplexity (Table 7, p.16):

| Model | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| L3-8B | 6.54 -> 6.46 | 7.59 -> 7.25 | 23.2 -> 13.4 |
| L3-70B | 3.55 -> 3.35 | 5.37 -> 4.70 | 18.5 -> 10.7 |
| L2-7B | 5.60 -> 5.54 | 6.08 -> 5.86 | 20.7 -> 9.02 |
| L2-13B | 5.00 -> 4.96 | 5.37 -> 5.20 | 10.9 -> 7.72 |
| L2-70B | 3.41 -> 3.40 | 3.72 -> 3.66 | 5.60 -> 5.18 |

- The gain grows monotonically as bits drop: about 1% at 4 bits, 2-12% at 3 bits, 7-56% at 2 bits (my arithmetic from the table). The paper's own summary is "reduce the perplexity by ~50%" at W2A16 (p.16); that holds for L2-7B (56%) and roughly L3-8B/L3-70B (42%), not L2-13B (29%) or L2-70B (7.5%).
- With A4 activations (Table 1, p.6): W4A4 gains are small on LLaMA2 (6.00->5.86, 5.30->5.17, 3.71->3.69) and large on LLaMA3-70B (9.44->6.93). W2A4 gains are large everywhere (102->17.9, 444->39.1, 32.6->11.2, 15.5->8.57, 6.68->5.64); paper states 20%-90% reduction (p.7).
- LLaMA3 is harder than LLaMA2 at every bit width and benefits more. LLaMA3-70B is anomalously bad under GPTQ (W4A4 9.44, worse than L3-8B's 7.80; W2A4 444 vs 102), and GPTAQ repairs much of it.
- Larger LLaMA2 models benefit least (L2-70B at 4 bits: 3.41->3.40 weight-only, 3.71->3.69 W4A4; zero-shot avg 76.1->76.4).
- 3-bit per-group symmetric with `act_order` and no rotation (Table 3, p.8): small gains on L2-13B (5.42->5.41), moderate on L3-8B-Instruct (9.04->8.86) and L2-7B (6.88->6.59).
- There is no 3-bit W-A result and no zero-shot accuracy at 2 or 3 bits with rotation; 2-bit evidence is perplexity only.

## Cross-layer error interaction and propagation

This is the paper's whole subject.

- Fig. 2 (p.3): per-channel input-activation MAE $|\tilde X - X|$ over block index for LLaMA3-8B under GPTQ (a) vs GPTAQ (b). Text claims the MAE "continues to increase" with depth under GPTQ and that this "reveals a fundamental bias in symmetric calibration" (p.3). The plotted values did not extract; I cannot give magnitudes. Colour scale ticks run 0.0-0.8.
- Mechanism: GPTQ's target $wX$ inherits upstream error, so each layer faithfully reproduces a drifted signal. GPTAQ re-targets every layer at the FP model's output $w\tilde X$, so each layer partly absorbs accumulated upstream error.
- Table 5 (p.8) isolates the two error sources: "minimizing the quantization error from current layer" (term 1) vs "from the previous layer" (term 2). Term 2 alone beats RTN and beats GPTQ on zero-shot accuracy (69.0 vs 67.1) while losing on perplexity (7.97 vs 7.80). Paper's conclusion: "quantization errors accumulated in previous layers should be taken into account during calibration".
- App. B.1 (p.16): "even weight-only quantization will introduce residual output error in the quantized model", i.e. propagation matters without activation quantization.
- Table 6 (p.9): for GPTQ, having activation quantization on during calibration does not change perplexity (7.80 vs 7.78; 6.00 vs 6.00) but helps accuracy slightly; GPTAQ benefits from A->W because $\Delta X$ then includes activation error; GPTAQ beats GPTQ in either order.
- Scope of the correction: it is strictly per-layer, per-linear-map, in the least-squares sense on that layer's output. It does not model how a layer's residual passes through nonlinearities, attention, or the residual stream, and there is no block-level or end-to-end objective. The FP stream $\tilde X$ is the input the layer *would* have seen in the FP model, so the target is the FP layer output, not the FP block output.
- No analysis of whether correcting toward $w\tilde X$ can overfit the calibration set (the correction fits $n$ free weights per row to a residual over $k$ tokens), though the 10% damping on ViTs "for improved generalization" (p.6) hints at it.

## Compute cost

- GPU hours on one A100 (Table 2, p.7): 7B/8B 0.2 -> 0.3 h; 13B 0.4 -> 0.5 h; 70B 1.8 -> 2.7 h (50% more). SpinQuant rotation learning adds 3.3-4.0 h (7B-13B) and 28 h (70B), and in practice runs on 8 A100s.
- Fig. 4 (p.9, described in Sec. 5.6): parallel computation of $P$ takes under 1 ms and is more than $10^4$x faster than the row-by-row form (Eq. 16); GPTAQ adds under 10% latency per layer for $n < 4096$ (bottleneck is the quantizer), and 30-40% for larger $n$ (bottleneck is $\Delta W$). Tested with PyTorch 2.4.1, assuming $\Delta XX^\top$ and $L$ precomputed.
- Complexity: naive residual refresh $O(mnk)$ per step; decomposed second term $O(mn)$ per step (pp.4-5).
- Memory (App. C, pp.16-17): extra $n\times n$ matrix $P$ (Table 8). Per-layer calibration memory on LLaMA2-7B with B=128 (Table 9, p.17): attention projections 0.13 -> 0.16 GB; up/gate_proj 0.29 -> 0.32 GB; down_proj (4096x11008) 0.48 -> 0.70 GB. Storing $\tilde X$ for one block costs $O(nkl)$, about 12 GB on LLaMA2-7B, and can be offloaded to CPU with "negligible overhead".
- LLaMA3.1-405B (126 blocks) and EVA-02 quantized on a single A100 (p.8); no wall-clock given for these.
- "20 more lines of code than GPTQ" (abstract).

## Hidden assumptions and implementation tricks

- $\Delta X$ is treated as fixed during a layer's column sweep. The decomposition $R = \sum_q W_{:,q}\Delta X_{q,:}$ uses the *current* (already-updated) $W_{:,q}$ at step $q$, so the residual being corrected is that of the compensated weights, not the original ones. The paper asserts this removes the need to re-estimate $R$ (p.5) but does not prove the sequential column-wise scheme equals the joint optimum of Eq. 11; it is a greedy per-neuron approximation.
- In Algorithm 1 the correction uses $W_{:,j}$ (pre-rounding, post-compensation) rather than $Q_{:,j}$. Under Eq. 14 that is the stated design, but it means the term corrects the residual of the unquantized column.
- Arbitrary column order is justified only by citing GPTQ's finding, plus `act_order` when it helps (ViT, Table 3).
- $P$ uses $X^\top$ of the quantized-path input and the same damped $H$; the damping also regularises the correction.
- Within a block, layer inputs on the quantized path are captured by re-forwarding the partially quantized block per layer (Algorithm 2), whereas $\tilde X$ per layer is captured once from the FP block. So for a layer inside a block, $\tilde X$ is the input given FP upstream layers *and* an FP block input.
- Baseline asymmetry: GPTQ numbers use W->A order and GPTAQ A->W in the headline tables (footnote 2, p.6). Table 6 shows part of the headline gain is the order (L3-8B: 7.68 under W->A vs 7.36 under A->W).
- Activation clipping 0.9, MSE weight clipping, per-token activation quantization inherited from QuaRot.
- All LLM W-A results depend on rotation; no GPTAQ W-A result without QuaRot/SpinQuant.

## Findings buried in appendices

- Table 7 (p.16) is the only full 2/3/4-bit sweep and the best evidence for the bit-width trend; it is not in the main text.
- AWQ collapses at W2A16 (perplexity $10^3$-$10^6$) and is poor at W3A16 on L2-7B (14.2) in the per-channel setting (Table 7), whereas with group size 128 at 3 bits it is competitive (Table 3: 6.75 on L2-7B, better than GPTQ's 6.88).
- QuaRot+RTN at 4-bit weight-only is very bad on L3-70B (16.7) while fine on L2-70B (3.66) (Table 7): LLaMA3-70B is unusually quantization-fragile.
- down_proj is where GPTAQ's memory overhead concentrates (0.48 -> 0.70 GB, Table 9).
- $\tilde X$ costs about 12 GB transiently for LLaMA2-7B (p.16).

## Contradictions with other work stated by the paper

- Positions itself against GPTQ/OBQ's "symmetric treatment of input activations" as a "key limitation" (p.3).
- Against the QuaRot/SpinQuant convention of quantizing weights first and adding activation quantization afterwards (Sec. 5.5.2, pp.8-9).
- Claims QuaRot+GPTAQ (finetuning-free) matches SpinQuant+GPTQ (finetuning-based) on average accuracy, e.g. L2-7B 5.85 / 68.1 vs 5.90 / 67.1 (p.7).
- Claims to be "the first to validate the W2A4 perplexity results in language transformers" (p.7).
- States that finetuning-based methods such as PV-Tuning need "8 A100 GPUs running for 8 days" for a 70B model (p.1).

## Internal inconsistencies found in the PDF

- LLaMA3.1-405B GPTAQ perplexity: Table 4 says **3.48**; the text (p.8) says "Our GPTAQ achieves **4.32** perplexity" and then "reduces perplexity by 2.3" versus GPTQ's 5.82, which matches 3.48, not 4.32.
- FP16 LLaMA3-8B Wiki2: 6.14 in Tables 1 and 7, 6.44 in Tables 2 and 6.
- FP16 LLaMA3-70B Wiki2: 2.85 in Tables 1 and 7, 3.32 in Table 2 (identical to the L2-70B value, so possibly a copy error).
- L2-7B W4A4 GPTAQ: 5.86 (Table 1) vs 5.85 (Table 2, text); L3-8B 7.37 vs 7.36; L3-70B 6.93 vs 6.94. Rounding-level.
- Text says GPTAQ beats GPTQ "by 1% on 4-bit DeiT-S" (p.6); table gives 71.9 -> 72.8 (0.9).
- "intermediate size of 8096" for LLaMA3.1-405B (p.8), likely a typo.
- Abstract says EVA-02 "achieves 90% pretraining Imagenet accuracy"; Sec. 5.4 says 90.05% top-1.

## Limitations and open questions

- The paper has no limitations section.
- No calibration-size, calibration-source, sequence-length or seed sensitivity; single runs, no variance.
- No demonstration that the improved fit to FP outputs on calibration data does not overfit at 2 bits; perplexity is evaluated on WikiText-2, the same corpus used for calibration in Tables 1, 2, 7.
- Perplexity and zero-shot accuracy disagree in Table 5 (term 2 alone: worse ppl, better accuracy), unexplained.
- Fig. 2 shows input MAE, but there is no quantitative per-block error table, and no end-to-end output-error measurement.
- Greedy per-neuron residual correction vs the jointly optimal Eq. 11 is not compared empirically.
- No results combining GPTAQ with block-wise finetuning, vector quantization or mixed precision; no W3A4; no 2-bit zero-shot accuracy.
- Does the $\tilde X$ target remain the right one deep in the network when the quantized stream has drifted far (2-bit)? Correcting toward the FP layer output from a very different input may demand large weight changes; the paper gives no weight-perturbation statistics.
- The L2-7B GPTQ C4 value in Table 3 (14.02) needs checking against the code or other reports before citing.
