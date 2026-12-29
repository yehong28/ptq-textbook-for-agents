# QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

- **Source file:** `ptq/inbox/pdf/QuaRot.pdf` (21 pages). Title on p.1 matches the filename.
- **Authors / affiliations (p.1):** Saleh Ashkboos (ETH Zurich), Amirkeivan Mohtashami (EPFL), Maximilian L. Croci (Microsoft Research), Bo Li (ETH Zurich), Pashmina Cameron (Microsoft), Martin Jaggi (EPFL), Dan Alistarh (IST Austria & NeuralMagic), Torsten Hoefler (ETH Zurich), James Hensman (Microsoft Research).
- **Venue / date / id (p.1 footer):** 38th Conference on Neural Information Processing Systems (NeurIPS 2024); arXiv:2404.00456v2 [cs.LG], 29 Oct 2024. Code: github.com/spcl/QuaRot.
- **Read coverage:** all 21 pages read in full from pypdf text extraction: main text pp.1-10, references pp.10-12, appendices A.1-A.10 pp.13-21. Figures 1, 2, 3, 5, 6 were read only via captions and extracted node labels (no image inspection); Figure 4 and Figure 7 bar values came through as text. Tables 1, 2, 3, 10, 12 have rows merged onto one line by extraction but every number is unambiguous; no table was unreadable.
- Anything not from the PDF text is marked [FROM MEMORY]. Items marked [READER] are my own arithmetic or observations on the PDF numbers.

## 1. Core problem

Joint weight + activation + KV-cache quantization at 4 bits. Activations in the residual stream have large outlier features (Fig. 1, p.2: input to the FFN block of layer 10 of LLaMA2-7B), which makes activation quantization much harder than weight quantization, "especially for the 4-bit case" (p.1). Prior 4-bit W+A work keeps outlier features in higher precision using a calibration set (Atom: mixed-precision MatMul kernel; QUIK: keeps down-projection in 8 bits) (p.2). QuaRot instead rotates the network with randomized Hadamard matrices so the function is unchanged but hidden states are outlier-free, so that "all matrix multiplications are performed in 4 bits, without any channels identified for retention in higher precision" (abstract, p.1).

Positioning vs QuIP/QuIP# (pp.2-3): those apply two-sided rotations per weight matrix for weight-only quantization and undo them in the forward pass (two Hadamard transforms per weight matrix). QuaRot fuses rotations into weights via SliceGPT's computational invariance and needs only 1.5 online Hadamard transforms per transformer layer (p.3; printed as "1 1/2"), and, unlike QuIP#, the activations are incoherence-processed as well.

## 2. Mathematics

### 2.1 Hadamard matrices (Sec. 3.1, p.3)

Walsh-Hadamard, $d = 2^n$:

$$H_2 = \tfrac{1}{\sqrt 2}\begin{bmatrix}1 & 1\\ 1 & -1\end{bmatrix},\qquad H_{2^n} = H_2 \otimes H_{2^{n-1}} \quad (1)$$

$Hx$ costs $O(d\log_2 d)$. For $d \neq 2^n$: factor $d = 2^n m$ with $m$ the size of a known Hadamard matrix (Sloane's library), $H_d = H_{2^n}\otimes H_m$, cost $O(d(m+n))$. Randomized Hadamard: $\tilde H = H\,\mathrm{diag}(s)$, $s\in\{\pm1\}^d$ random; still orthogonal.

### 2.2 Incoherence (Sec. 3.2, p.3)

$W\in\mathbb{R}^{m\times n}$ is $\mu$-incoherent if

$$\max(W) \le \mu\,\lVert W\rVert_F/\sqrt{mn} \quad (2)$$

(element-wise max). Note the paper's wording: "A weight matrix that has high incoherence is hard to quantize" - i.e. large $\mu$ is bad (p.3). No bound on $\mu$ after rotation is proved in this paper; the incoherence argument is borrowed from Chee et al. / Tseng et al. and supported only empirically by Fig. 1.

### 2.3 Computational invariance (Sec. 3.4, p.4)

With RMSNorm reduced to row normalisation $x_i \leftarrow x_i/\lVert x_i\rVert$ (the scale $\mathrm{diag}(\alpha)$ absorbed into the adjacent weight first), for orthogonal $Q$:

$$\mathrm{RMSNorm}(X) = \mathrm{RMSNorm}(XQ^\top)\,Q \quad (3)$$

Derivation [READER, one line the paper leaves implicit]: $\lVert x_iQ^\top\rVert = \lVert x_i\rVert$, so $\mathrm{RMSNorm}(XQ^\top) = \mathrm{RMSNorm}(X)Q^\top$; right-multiply by $Q$. Note eq. (3) is written with $Q^\top$ on the residual stream whereas Stage 1a and Figs. 3/6 use $X\leftarrow XQ$ with input weights $Q^\top\mathrm{diag}(\alpha)W$ and output weights $WQ$; the two are the same statement with $Q\leftrightarrow Q^\top$.

Consequently input-side matrices ($W_{gate}, W_{up}, W_q, W_k, W_v$) are left-multiplied and output-side matrices ($W_{down}, W_{out}$) right-multiplied so the rotations cancel through the norm.

### 2.4 Stage 1a - global residual rotation (p.5)

$$W_k \leftarrow Q^\top\,\mathrm{diag}(\alpha)\,W_k \quad (4)$$

and likewise for other input-side matrices; output-side matrices are post-multiplied by $Q$. $Q$ is ONE randomized Hadamard matrix of hidden size, shared by the whole network. Residual stream becomes $X\leftarrow XQ$. No runtime cost.

### 2.5 Stage 1b - FFN (p.5)

Insert an online Hadamard on the FFN intermediate activation before down-projection and fuse the inverse: $W_{down}\leftarrow H W_{down}$, giving in total $H W_{down} Q$ (Fig. 3, p.5). $W_{up}, W_{gate}$ become $Q^\top\mathrm{diag}(\alpha)W$ and need no online transform.

### 2.6 Stage 1c - value / out projection (pp.5-6)

$$Y = \mathrm{concat}[(P_1V_1)\dots(P_{n_h}V_{n_h})]\,W_{out} \quad (5)$$
$$\;\;= \sum_{h=1}^{H} P_h X W_v^{(h)} W_{out}^{(h)} \quad (6)$$

so $W_v^{(h)}W_{out}^{(h)}$ is an implicit product per head and a head-size Hadamard can be inserted for free:

$$W_v^{(h)}\leftarrow W_v^{(h)}H_{d_h},\quad W_{out}^{(h)}\leftarrow H_{d_h}W_{out}^{(h)} \quad (7)$$
$$W_v\leftarrow W_v(I\otimes H_{d_h}),\quad W_{out}\leftarrow (I\otimes H_{d_h})W_{out} \quad (8)$$

To get a full (cross-head) Hadamard on the input of $W_{out}$, use

$$H_{n_h\times d_h} = (I\otimes H_{d_h})(H_{n_h}\otimes I) \quad (9)$$

valid when $n_h$ and $d_h$ are both powers of 2. The remaining factor $(H_{n_h}\otimes I)$ is fused into $W_{out}$ (so $W_{out}\leftarrow HW_{out}$) and applied online as $Z\leftarrow Z(H_{n_h}\otimes I)$ - the "Hadamard heads" block of Fig. 6, a reshape plus WHT over the head axis. (The PDF text on p.6 prints "$(H_{d_h}\otimes I)$" for this remaining factor; from eq. (9) it must be $(H_{n_h}\otimes I)$ - typo in the paper [READER].)

### 2.7 Stage 1d - keys / queries (p.6)

$$Q\leftarrow \mathrm{Pos}(XW_q),\quad K\leftarrow \mathrm{Pos}(XW_k) \quad (10,11)$$
$$P_h \leftarrow \mathrm{Softmax}(\alpha\,\mathrm{Pos}(Q_h)\mathrm{Pos}(K_h^\top)\odot M) \quad (12)$$

RoPE ($\mathrm{Pos}$) sits between the weights and the product, so the Hadamard cannot be fused; it is applied online head-wise after RoPE:

$$Q\leftarrow \mathrm{Pos}(XW_q)(I\otimes H_{d_h}),\quad K\leftarrow \mathrm{Pos}(XW_k)(I\otimes H_{d_h}) \quad (13,14)$$

$Q_hH H^\top K_h^\top = Q_hK_h^\top$, scores unchanged. They choose Post-RoPE caching (vs KVQuant's Pre-RoPE caching) because at decode time only one new token needs a Hadamard, whereas Pre-RoPE would require an inverse rotation of cached keys for every query (p.6).

### 2.8 Quantizers (Stage 2, pp.6-7; Setup p.7)

- Weights: GPTQ (default) or RTN, per-column (per-channel) symmetric, clipping ratio by linear search over squared error per column (p.7, A.2 p.13).
- Activations (inputs of every linear layer): per-token symmetric RTN, scale $= \max_j|x_{ij}|/7$ per row (p.7), with constant clipping ratio 0.9. Dequantize: cast INT32 GEMM output to FP16, multiply by row scale (input) and column scale (weight).
- KV cache: asymmetric, group size 128 (= head dim), constant clipping ratio 0.95. Queries stay FP16; KV segments are dequantized and the dot product is done in FP16, with an online softmax as in FlashAttention (p.7).
- RMSNorm (without scale) left in FP32 (p.7).

## 3. Algorithm (pseudocode, reconstructed from Sec. 4 and App. A.1)

```
# Stage 1: function-preserving rotation, full precision, no data
fuse RMSNorm/LayerNorm scale diag(alpha) into the following input-side weights
Q <- randomized Hadamard of size d_model (H diag(s)); one Q for the whole model
embeddings / every block-output matrix (W_down, W_out):  W <- W Q
every block-input matrix (W_q, W_k, W_v, W_up, W_gate, head): W <- Q^T diag(alpha) W
for each layer:
    # FFN
    W_down <- H W_down                 # total: H W_down Q
    insert online Hadamard before W_down
    # attention values
    W_v   <- W_v (I (x) H_dh)
    W_out <- H W_out                   # = (H_nh (x) I)(I (x) H_dh) W_out, total H W_out Q
    insert online "Hadamard heads"  Z <- Z (H_nh (x) I) before W_out
    # attention keys/queries
    insert online head-wise Hadamard after RoPE on Q and K

# Stage 2: quantize
weights: GPTQ (128 x 2048 WikiText-2 train) or RTN; per-column symmetric, MSE clip search
insert per-token symmetric RTN quantizer (clip 0.9) at input of every linear layer
insert asymmetric group-128 quantizer (clip 0.95) on K and V after RoPE/Hadamard
```

## 4. Calibration setup and calibration-sensitivity evidence

- GPTQ calibration: 128 samples from the WikiText-2 training set, sequence length 2048 (Setup, p.7). Evaluation perplexity is also WikiText-2 (same distribution as calibration; the paper does not comment on this).
- No experiment varies the calibration dataset, the number of samples, the sequence length, or the seed. There is no calibration-sensitivity study in the paper.
- The only calibration-related evidence is the data-free RTN path: "RTN does not need any calibration set or hyper-parameter" (p.9), and Tables 3/9 give GPTQ-vs-RTN gaps at INT4 that shrink with model size: PPL gap 2.27 on 7B and 0.34 on 70B as stated on p.9 (from the table values 8.37-6.10 = 2.27 and 4.14-3.79 = 0.35 [READER]; the sentence cites "Table 3 and 2" but the GPTQ PPL is in Table 1).
- Activation and KV quantizers use no calibration: scales are computed online per token / per group; only two constant clipping ratios (0.9, 0.95) were chosen by the ablation in Table 5 (p.14) on LLaMA2-7B and are said to match Atom's finding.
- The random sign vector $s$ of $Q$ is a source of variance that is never reported (no seeds, no error bars anywhere).

## 5. Empirical results (exact references)

### 5.1 Main W4A4KV4 perplexity - Table 1, p.8 (WikiText-2, seq 2048)

| Method | Weight quant | #Outlier features | 7B | 13B | 70B |
|---|---|---|---|---|---|
| Baseline | - | - | 5.47 | 4.88 | 3.32 |
| SmoothQuant | RTN | 0 | 83.12 | 35.88 | - |
| OmniQuant | RTN | 0 | 14.26 | 12.30 | - |
| QUIK-4B | GPTQ | 256 | 8.87 | 7.78 | 6.91 |
| QuaRot | GPTQ | 0 | 6.10 | 5.40 | 3.79 |
| Atom-128G | GPTQ-128G | 128 | 6.03 | 5.26 | - |
| QuaRot-128G | GPTQ-128G | 0 | 5.93 | 5.26 | 3.61 |

SmoothQuant and OmniQuant numbers are taken from the OmniQuant paper, not re-run (caption). Text claims "at most 0.63 perplexity loss (0.47 on LLAMA2-70B)" (p.7).

### 5.2 Zero-shot, A4W4KV4 GPTQ - Table 2, p.8 (average of PIQA, WinoGrande, HellaSwag, Arc-e, Arc-c, LAMBADA)

| Model | FP16 avg | QuaRot avg |
|---|---|---|
| LLaMA2-7B | 69.82 | 65.64 |
| LLaMA2-13B | 72.59 | 69.79 |
| LLaMA2-70B | 77.07 | 75.98 |

"at most 4.18% average score loss (1.09% for 70B)" (p.7).

### 5.3 Bit-width sweep, all of W/A/KV - Table 9, p.16 (PPL / zero-shot avg)

| Model | Method | INT4 | INT6 | INT8 |
|---|---|---|---|---|
| 7B (FP16 5.47 / 69.82) | QuaRot-RTN | 8.37 / 58.26 | 5.56 / 69.42 | 5.50 / 69.65 |
| | QuaRot-GPTQ | 6.10 / 65.64 | 5.52 / 69.77 | 5.50 / 69.81 |
| 13B (4.88 / 72.59) | QuaRot-RTN | 6.09 / 67.16 | 4.95 / 72.56 | 4.90 / 72.46 |
| | QuaRot-GPTQ | 5.40 / 69.79 | 4.92 / 72.60 | 4.90 / 72.49 |
| 70B (3.32 / 77.07) | QuaRot-RTN | 4.14 / 73.63 | 3.36 / 77.21 | 3.33 / 77.17 |
| | QuaRot-GPTQ | 3.79 / 75.98 | 3.35 / 77.02 | 3.33 / 77.28 |

Table 3 (p.9) is the 7B/70B RTN INT4/INT8 subset of this.

### 5.4 Group size - Table 4, p.9 (4-bit, GPTQ, KV group fixed at 128)

| | 7B | 13B | 70B |
|---|---|---|---|
| QuaRot (no groups) | 6.10 | 5.40 | 3.79 |
| 256G | 5.98 | 5.28 | 3.63 |
| 128G | 5.93 | 5.26 | 3.61 |
| 64G | 5.88 | 5.25 | 3.58 |

### 5.5 Clipping ratio - Table 5, p.14 (LLaMA2-7B, only that component quantized)

| Clip | 1.0 | 0.95 | 0.9 | 0.85 |
|---|---|---|---|---|
| Input quantization | 5.938 | 5.910 | 5.828 | 5.850 |
| KV cache quantization | 5.513 | 5.510 | 5.517 | 5.532 |

[READER] Table 5 thus isolates 4-bit activation quantization alone on 7B at 5.83 PPL (+0.36 over 5.47), and Table 6 isolates KV4 at 5.51 (+0.04), Table 7 isolates W4 GPTQ (asymmetric) at 5.60 (+0.13). The combined W4A4KV4 result is 6.10 (+0.63), i.e. larger than the sum of the isolated losses (0.36+0.04+0.13 = 0.53); note Table 7 uses asymmetric weights while the main setup is symmetric, so this is not a clean decomposition.

### 5.6 KV-cache bit-width - Table 6, p.14 (rest of model full precision; asymmetric, group 128)

| K bits | V bits | 7B | 13B | 70B |
|---|---|---|---|---|
| 16 | 16 | 5.47 | 4.88 | 3.32 |
| 4 | 4 | 5.51 | 4.91 | 3.33 |
| 4 | 3 | 5.54 | 4.93 | 3.35 |
| 4 | 2 | 5.75 | 5.09 | 3.43 |
| 3 | 4 | 5.65 | 5.01 | 3.38 |
| 3 | 3 | 5.68 | 5.02 | 3.39 |
| 3 | 2 | 5.93 | 5.21 | 3.48 |
| 2 | 4 | 8.06 | 6.42 | 3.89 |
| 2 | 3 | 8.18 | 6.50 | 3.92 |
| 2 | 2 | 9.23 | 7.07 | 4.13 |

### 5.7 Weight-only 4/3/2-bit - Table 7, p.15 (asymmetric per-column, A and KV in FP16; Inf = PPL > 100, NaN = GPTQ failed)

| Method | 7B W4 | 7B W3 | 7B W2 | 13B W4 | 13B W3 | 13B W2 | 70B W4 | 70B W3 | 70B W2 |
|---|---|---|---|---|---|---|---|---|---|
| RTN | 6.99 | Inf | Inf | 6.32 | Inf | Inf | 4.45 | 42.11 | Inf |
| GPTQ | 8.25 | NaN | NaN | 5.65 | 9.51 | Inf | 3.87 | 5.91 | 25.30 |
| QuaRot-RTN | 6.76 | Inf | Inf | 5.48 | 48.89 | Inf | 3.66 | 5.25 | Inf |
| QuaRot-GPTQ | 5.60 | 6.09 | 22.07 | 5.00 | 5.37 | 10.41 | 3.41 | 3.72 | 5.60 |

(Baseline 5.47 / 4.88 / 3.32.)

### 5.8 Random orthogonal vs Hadamard - Table 8, p.15 (4-bit)

| | 7B | 13B | 70B |
|---|---|---|---|
| QuaRot (Random orthogonal via QR) | 7.45 | 5.84 | 4.07 |
| QuaRot (Hadamard) | 6.10 | 5.40 | 3.79 |

Gap 1.35 on 7B, 0.28 on 70B (p.15). Only the fused $Q$ is swapped; the online transforms stay Hadamard.

### 5.9 FP16 vs FP32 online Hadamard - Table 10, p.16

7B: FP32 6.10 / 65.64, FP16 6.08 / 66.21. 13B: FP32 5.40 / 69.79, FP16 5.40 / 69.72. Treated as noise (p.15).

### 5.10 LLaMA-3 - Tables 11 and 12, p.17 (4-bit)

| | 8B | 70B |
|---|---|---|
| Baseline PPL | 6.14 | 2.86 |
| QuaRot (GPTQ) | 8.16 | 6.66 |
| QuaRot-128G | 7.36 | 5.51 |

Zero-shot avg: LLaMA3-8B 73.22 -> 65.18; LLaMA3-70B 79.94 -> 69.21. The paper says only that LLaMA-3 "is more sensitive to quantization" (p.16).

### 5.11 Phi-3-mini-4k-instruct - Table 13, p.17 (revision ff07dc01)

FP16 6.35 / 73.11. RTN: INT4 11.69 / 56.12, INT6 6.78 / 71.98, INT8 6.58 / 73.02. GPTQ: INT4 7.85 / 66.34, INT6 6.63 / 72.67, INT8 6.58 / 73.18.

### 5.12 Performance (RTX 3090, single transformer block)

- Prefill speedup, seq 2048 (Fig. 4 left p.8; Table 16 p.20): 7B 1.97x / 2.06x / 2.11x / 2.14x / 2.16x at batch 1/4/16/32/64; 70B 3.16x / 3.27x / 3.32x / 3.33x at batch 1/4/16/32.
- Peak memory saving decoding (Fig. 4 right p.8; Table 17 p.21): 7B batch 16: 3.63x-3.75x over seq 256-4096; 7B batch 1: 3.60x-3.67x; 70B batch 16: 3.89x throughout; 70B batch 1: 3.92x.
- 4-bit linear layer, batch 1, seq 2048 (Fig. 7, p.18), ms: 7B FFN size FP16 2.57 / INT4 0.75 / INT4+Had 0.80; 13B 3.98 / 1.06 / 1.14; 70B 12.45 / 2.88 / 2.91. Stated 3.2x (7B) and 4.3x (70B) speedup; Hadamard adds at most 7% (p.18). Full grid in Table 14, p.19.
- Decode with 4-bit KV cache, 2047 cached tokens (Table 15, p.20): INT4 is slower than FP16 up to batch 8 (e.g. 32x128 heads, batch 1: FP16 0.713 ms vs INT4+FP32 Had 1.163 ms); faster from batch 16 (32x128, batch 32: 2.098 vs 1.247 ms). Text: up to 1.72x for the 7B layer size at larger batch (p.18).

## 6. How results differ at 2, 3 and 4 bits

The paper's headline setting is 4-bit W/A/KV only. It never reports activations below 4 bits. Sub-4-bit evidence is limited to two ablations:

**Weights only (Table 7, p.15), QuaRot-GPTQ:**
- 4-bit: near-lossless at all sizes (5.60 / 5.00 / 3.41 vs 5.47 / 4.88 / 3.32).
- 3-bit: usable (6.09 / 5.37 / 3.72); plain GPTQ is NaN on 7B, 9.51 on 13B, 5.91 on 70B.
- 2-bit: breaks on small models (22.07 on 7B, 10.41 on 13B) and is "non-trivial" only on 70B (5.60) (p.14). Plain GPTQ is NaN / Inf / 25.30.
- RTN with rotation still collapses at 3 bits on 7B (Inf) and 13B (48.89), is usable only on 70B (5.25), and is Inf at 2 bits for every model. So rotation alone does not rescue sub-4-bit; error feedback (GPTQ) is required, and the two effects are complementary - the paper's phrase is that QuaRot "improves the quality more in lower precision (2-3 bits)" (p.14).
- Noteworthy: un-rotated GPTQ at W4 on 7B (8.25) is worse than un-rotated RTN (6.99) in this table. The paper does not comment on this [READER].

**KV cache only (Table 6, p.14):**
- 4 and 3 bits: at most 0.21 PPL degradation at 3/3 (7B 5.68; 70B +0.07).
- 2-bit values with 4-bit keys: mild (7B 5.75).
- 2-bit keys: sharp cliff (7B 8.06 with 4-bit values; 9.23 at 2/2).
- Keys are more sensitive than values: K4V3 costs +0.03 (vs K4V4) while K3V4 costs +0.18 on 7B; the paper states this matches KVQuant and KIVI (p.14).

**Above 4 bits (Table 9, p.16):** INT6 and INT8 with RTN are claimed lossless; the largest INT6-RTN PPL deviations are +0.09 (7B), +0.07 (13B), +0.04 (70B) [READER arithmetic], so "lossless" is approximate at 6 bits.

## 7. Cross-layer / cross-block error interaction and propagation

The paper contains no analysis of error propagation or accumulation across layers. Relevant facts only:
- The transform is exactly function-preserving in full precision, so all loss comes from the quantizers; there is no layer-wise error budget, no per-layer sensitivity plot, and no measurement of how activation-quantization noise accumulates along the residual stream.
- The residual stream itself is NOT quantized: it stays FP16 (Figs. 3 and 6), and "quantizing the residuals" is listed as future work (p.10). Quantization noise is therefore injected at every linear-layer input and accumulates in a full-precision residual.
- A single $Q$ is shared across all layers (Stage 1a), which couples every block's input/output basis; per-layer rotations are impossible without online cost because of the skip connections [READER inference from Sec. 3.4].
- GPTQ is applied after rotation with standard settings; the paper does not say whether GPTQ's layer inputs are taken from the already-quantized-activation model or from full-precision activations, nor whether calibration is sequential through quantized blocks. Not stated in the PDF.
- Indirect evidence of non-additivity: see the [READER] note under Table 5 (isolated component losses vs the combined 6.10 on 7B).
- LLaMA3-70B degrades much more than LLaMA3-8B in absolute PPL (2.86 -> 6.66 vs 6.14 -> 8.16, Table 11), the opposite of the LLaMA-2 trend where larger models are more robust; unexplained in the paper and a candidate for a depth/propagation effect [READER speculation].

## 8. Compute cost

- Rotation of LLaMA2-70B: 5 minutes; GPTQ on top: a further 2 hours; single NVIDIA A100 (p.7).
- Runtime overhead: 1.5 Hadamard transforms per layer by the paper's count (FFN full transform + head-axis transform before $W_{out}$), plus head-wise Hadamards on queries and keys; measured at most 7% on the linear layer (p.18).
- Kernels: CUTLASS INT4 GEMM on TensorCore with INT32 accumulator; FlashInfer for the quantized KV cache; all timing on RTX 3090, on a single transformer block because the full model does not fit for large batches (pp.7-8).

## 9. Hidden assumptions and implementation tricks

- Pre-norm architecture with RMSNorm/LayerNorm whose scale can be fused into the next weights (p.4). LayerNorm additionally needs mean-centering handled; the paper only says the "linear parts" are fused (p.4) and gives no detail.
- Eq. (9) needs $n_h$ and $d_h$ to be powers of 2 (p.6). Hidden sizes that are not powers of 2 need a known Hadamard of size $m$ with $d = 2^n m$ (p.3).
- Activation quantization is dynamic per-token (a max over each token's vector at runtime) and clipped at 0.9; KV is asymmetric with per-group (128) ranges at 0.95 clip. These dynamic scales are a real runtime cost and a non-trivial part of the "4-bit" result.
- "128G" variants store extra scales per group and need more complex kernels (p.9); the headline QuaRot row has no grouping for W/A but KV always uses group 128.
- Table 7's weight-only study uses asymmetric quantization, whereas the main pipeline uses symmetric weights; numbers are not directly comparable across the two.
- RMSNorm stays FP32; queries FP16; the attention dot product is computed in FP16 after dequantizing KV (p.7). So "all matrix multiplications in 4 bits" refers to the linear layers, not the attention score/value products.
- Online Hadamards are FP32 in all accuracy experiments (A.7, p.15), though Fig. 3's caption describes the signal as FP16 at that point; Table 10 shows FP16 is equivalent.
- Baselines SmoothQuant/OmniQuant are copied from OmniQuant's paper (Table 1 caption), and QUIK is run in a degraded "all layers 4-bit" configuration.

## 10. Findings buried in appendices

- Hadamard beats a random orthogonal matrix by a wide margin on small models (Table 8, p.15: 7.45 vs 6.10 on 7B), so the benefit is not just "any rotation".
- Keys are far more sensitive than values; 2-bit keys are a cliff (Table 6, p.14).
- LLaMA-3 is much harder: 70B goes 2.86 -> 6.66 PPL and loses about 10.7 points of zero-shot average (Tables 11-12, p.17).
- Phi-3-mini at INT4-RTN loses 17 points of zero-shot average (73.11 -> 56.12, Table 13, p.17).
- The 4-bit KV cache is slower than FP16 for batch <= 8 (Table 15, p.20).
- Un-rotated GPTQ fails (NaN) at 3 and 2 bits on LLaMA2-7B (Table 7, p.15).

## 11. Contradictions and inconsistencies

Stated by the paper against other work:
- Against Atom/QUIK: outlier channels need not be kept in higher precision (pp.1-2, Table 1).
- Against QuIP#-style two-sided online rotations: fusing gives the same incoherence benefit with fewer online transforms (pp.3, 5).
- Against KVQuant's Pre-RoPE caching: Post-RoPE is preferred for decode cost (p.6).
- Agreement, not contradiction, with KVQuant/KIVI on key sensitivity (p.14) and with Atom on clipping ratios (p.14).

Internal inconsistencies I found [READER]:
- Conclusion (pp.9-10) says LLaMA2-70B gets "a 2.16x speedup" and "up to 3.39x memory saving"; the abstract/intro, Fig. 4 and Tables 16-17 say up to 3.33x speedup for 70B (2.16x is the 7B figure) and 3.89x memory saving.
- Sec. A.6 text says Table 9 covers "both 6 and 8 bits"; the table covers 4, 6 and 8.
- p.9 cites "Table 3 and 2" for a perplexity gap that requires Table 1 (or Table 9).
- p.6 prints $(H_{d_h}\otimes I)$ where eq. (9) requires $(H_{n_h}\otimes I)$.
- Table 17's 7B batch-1 saving at seq 1024 is printed 3.66x and at 4096 3.60x, i.e. not monotone, unlike batch 16.

## 12. Limitations and open questions

Stated by the authors (p.10): residuals are not quantized; mixture-of-experts not covered.

Mine [READER]:
- No calibration-sensitivity, seed, or variance study; calibration and evaluation both use WikiText-2.
- No activation bit-width below 4; the 2/3-bit evidence is weight-only or KV-only.
- No theory: no incoherence bound for the rotated activations, no error-propagation analysis.
- Why Hadamard beats a Haar-like random orthogonal matrix is not explained.
- Why LLaMA-3 (especially 70B) is so much worse is not explained.
- Whether GPTQ's Hessians are collected with activation quantization enabled is not stated.
- Full-model throughput is never measured (single-block timings only).
