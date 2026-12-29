# CommVQ: Commutative Vector Quantization for KV Cache Compression

- **Authors (p.1):** Junyan Li, Yang Zhang, Muhammad Yusuf Hassan, Talha Chafekar, Tianle Cai, Zhile Ren, Pengsheng Guo, Binazir Karimzadeh, Colorado J Reed, Chong Wang, Chuang Gan
- **Affiliations (p.1):** UMass Amherst (1), MIT (2), Princeton (3), Apple Inc. (4). Footnote: all experiments conducted by Junyan Li at UMass Amherst.
- **Venue / date (p.1):** ICML 2025 (Proceedings of the 42nd ICML, Vancouver, PMLR 267). arXiv:2506.18879v1 [cs.CL], 23 Jun 2025.
- **Code (p.1):** https://github.com/UMass-Embodied-AGI/CommVQ
- **Source read:** `ptq/inbox/text/CommVQ.txt` (page-marked text of `ptq/inbox/pdf/CommVQ.pdf`).

## Read coverage

- Title verified on page 1; it matches the filename.
- 15 pages total, all read: main text pp.1-9, impact statement and references pp.10-11, Appendix A.1-A.5 pp.12-15.
- Figures were not seen (text extraction only): Fig. 1 (p.4), Fig. 2 NIAH heatmaps (p.8), Fig. 3 memory curves (p.9), Fig. 4 R ablation (p.14). Only captions and the prose describing them were read.
- Tables 1-11 extracted cleanly (one cell per line); no garbling noticed.

**Scope warning for the sprint:** this is NOT weight PTQ. It quantizes the KV cache (activations cached at inference) with a learned vector quantizer. Weights stay FP16. It has no 3-bit or 4-bit results, no layer-wise weight reconstruction, and nothing on cross-layer error. Its relevance is (a) a learned, calibration-trained codebook at 1-2 bits, (b) one domain-shift robustness table for the calibration data, (c) structured codebooks that commute with RoPE.

## Core problem

KV cache grows linearly with context and dominates memory for long contexts (p.1: LLaMA-3.1-8B, 128K context, batch 2 needs 88 GB of KV cache vs 16 GB of FP16 weights). Scalar KV quantizers (KIVI, KVQuant) collapse at 1 bit. Vector quantization is more accurate, but naive decode-then-attend costs N_c times vanilla attention (Eq. 15, p.4-5). The paper makes the key codebook commute with RoPE so decoding folds into the attention product.

## Mathematics

### Additive quantization (Sec. 4.1, p.3-4)

Per-token vector t_i in R^d (key or value). Encoder E (linear, activation, linear; Gumbel-softmax for differentiability) gives a binary code:

$$ s_i = E(t_i) \in \{0,1\}^{N_c}, \qquad \hat t_i = s_i C, \quad C \in \mathbb{R}^{N_c \times d} \quad \text{(Eq. 9)} $$

E and C trained by gradient descent on MSE between t_i and its reconstruction.

Storage per layer: FP16 is B x N x d x 2 x 16 bits; quantized is B x N x N_c x 2 x 1 bits, so

$$ \text{Avg. bit} = N_c / d \quad \text{(Eq. 10)} $$

d = 1024 for K/V of LLaMA-3.1-8B-Instruct (p.4), so N_c = 1024 gives 1 bit. [FROM MEMORY: d = 1024 rather than 4096 because of grouped-query attention, 8 KV heads x 128.]

### Cost of naive decoding (Eq. 11-15, p.4)

$$ K \leftarrow [\,s_i C_K R_i\,]_{i=0}^{N-1},\quad V \leftarrow S_V C_V,\quad \text{cost } O\big((2d+1)N + 2dN_cN\big) $$

The second term (decoding) is N_c times the vanilla attention term.

### RoPE commutativity (Sec. 3.2, p.3; Sec. 4.2, p.5)

RoPE is block-diagonal with 2x2 rotations R_m^i (angle m theta_i, theta_i = 10000^{-2(i-1)/d}). Property 1 (Eq. 7-8): any

$$ C = \begin{pmatrix} x & y \\ -y & x \end{pmatrix} $$

satisfies R C = C R (both are scaled rotations, i.e. complex multiplication).

Attention logit for key i (Eq. 16):

$$ \alpha_i = qR_t (s_i C_K R_i)^T = (qR_t) R_i^T C_K^T s_i^T $$

R_i depends on i so nothing is reusable. If C_K commutes with R_i, this becomes (qR_t) C_K^T R_i^T s_i^T and the heavy product (qR_t) C_K^T is computed once per query.

Per-subspace form. For 2-D subspace j, codebook C_K^j = {C_K^{jl}}, l = 0..N_c'-1, each a 2x2 matrix of the Eq. 7 form. The code s_i^j is a 2-vector with entries in {0..N_c'-1}; decoding (Eq. 18):

$$ \hat k_i^j = \sum_{l=0}^{N_{c'}-1} [s_i^j = l]\, C_K^{jl} $$

Appendix A.1 (p.12, Eq. 24-25) restates this: with s = {a, b},

$$ c_{a,b} = (1\ 0)\,C_K^j[a] + (0\ 1)\,C_K^j[b] $$

so the first row of matrix a plus the second row of matrix b; N_c'^2 cluster centres from 2 N_c' free parameters.

Derivation of reuse (Eq. 19, p.5):

$$ \alpha_i = \sum_j (q^jR_t^j)(\hat k_i^j R_i^j)^T = \sum_{j,l} (q^jR_t^j) R_i^{jT} C_K^{jlT} [s_i^j=l]^T = \sum_{j,l} (q^jR_t^j) C_K^{jlT} R_i^{jT} [s_i^j=l]^T $$

Objective (Eq. 20): minimise sum_i ||k-hat_i^j - k_i^j||^2 subject to Eq. 18; a constrained clustering problem.

### Bit accounting for keys (p.6)

A code needs 2 log2(N_c') bits per 2-D subvector. Group g consecutive subvectors to share one code, and apply R residual rounds (new codebook per round, fitted on the residual error):

$$ \text{Avg. bit} = \frac{R \log_2 N_{c'}}{g} \quad \text{(Eq. 21)} $$

1 bit: N_c' = 64, R = 11, g = 64 gives 66/64 = 1.03 (this is the 1.03 in Tables 1-3). 2 bit: R = 21 gives 126/64 = 1.97 (my arithmetic from Eq. 21; tables print 2.00).

### Value path (Eq. 22-23, p.6)

Reorder: Self-Attn = (Softmax(A) S_V) C_V. Cost falls from O(dN_cN + dN) to O(N_cN + dN_c). Total optimised cost:

$$ O\big((Rd + N_c + 1)N + d(N_c + RN_{c'})\big) $$

claimed to be about (R+1)/2 times vanilla attention, versus N_c times before.

### M-step closed form (Appendix A.2, p.12-13)

phi = stacked [x_l, y_l] (2N_c' dims), m = means of points assigned to each centre, S = diagonal of assignment counts, T in {-1,0,1}^{(2N_c'^2) x (2N_c')} the constant matrix mapping parameters to centres (Eq. 29-30). Then (Eq. 32-33):

$$ \min_\phi (T\phi - m)^T S (T\phi - m), \qquad \phi^* = (T^TST)^{-1}T^TSm $$

(weighted least squares). Typos in the PDF: Eq. 30 has an index "B" that should presumably be y; m is described as N_c'^2-dimensional although the means are 2-D; the text says it rewrites "Eqn. 18" where the objective is Eq. 20; Algorithm 1 says "while C converges".

## Algorithm (pseudocode)

```
# Offline, per layer. Calibration: subset of FineWeb-Edu.
# VALUES: encoder E_V (linear-act-linear + Gumbel-softmax), codebook C_V (N_c x d)
train E_V, C_V by SGD on || v - E_V(v) C_V ||^2

# KEYS: RoPE-commutative codebooks, per 2-D subspace group, R residual rounds
resid = K_calib
for r in 1..R:
    init C^(r) = {C^{jl}} with each C^{jl} = [[x_l, y_l], [-y_l, x_l]]
    for it in 1..iters:
        T_temp = exponentially decayed temperature
        # E-step (soft): W_ij = softmax_j( -D_ij / T_temp ), D = L2 distance to the N_c'^2 centres
        # M-step: m, S from W; phi* = (T^T S T)^-1 T^T S m
    codes^(r) = nearest centre (a, b), shared across g consecutive subvectors
    resid -= decode(codes^(r), C^(r))

# Inference
prefill: compute K, V; encode; store only binary/integer codes
decode step t:
    P = (q R_t) C_K^T            # once per query, reused for all N cached tokens
    alpha_i = sum over (j,l) of P[j,l] applied with R_i^{jT} and indicator [s_i^j = l]
    A = softmax(alpha / sqrt(d))
    out = (A S_V) C_V            # reorder: aggregate codes first, then one codebook multiply
```

## Empirical numbers (LLaMA-3.1-8B-Instruct unless stated)

**Table 1, p.7, LongBench average (8 tasks, max length 128K):**

| Method | Avg. bit | Average |
|---|---|---|
| FP16 | 16 | 48.05 |
| KIVI-2 | 3.00 | 47.62 |
| KVQuant-2 | 2.33 | 45.35 |
| VQLLM-2 | 2.00 | 45.45 |
| CommVQ-2 | 2.00 | 47.98 |
| KIVI-1 | 2.00 | 16.70 |
| KVQuant-1 | 1.33 | 5.88 |
| VQLLM-1 | 1.00 | 27.42 |
| CommVQ-1 | 1.03 | 44.94 |

Per-task CommVQ-2 / CommVQ-1 / FP16: Qasper 24.67 / 18.86 / 25.19; QMSum 24.36 / 23.02 / 23.31; MultiNews 26.48 / 24.34 / 26.82; TREC 72.50 / 69.00 / 72.50; TriviaQA 91.92 / 91.61 / 91.65; SAMSum 43.98 / 41.83 / 43.49; LCC 53.02 / 48.78 / 52.47; RepoBench-P 46.92 / 42.08 / 49.01.

Oddity as printed: KVQuant-2 Qasper is 41.86 and VQLLM-2 Qasper is 32.39, both far above FP16's 25.19. The paper does not comment. These inflate the baselines' averages.

**Table 2, p.7, InfiniteBench average (max length 128K):** FP16 48.67; KIVI-2 42.68; KVQuant-2 33.34; VQLLM-2 36.66; CommVQ-2 42.75; KIVI-1 15.04; KVQuant-1 2.56; VQLLM-1 18.48; CommVQ-1 36.76.
- R.KV (UUID key-value retrieval): FP16 55.20; KIVI-2 0.60; KVQuant-2 0.00; VQLLM-2 0.00; CommVQ-2 12.20; every 1-bit method 0.00, CommVQ-1 included.
- R.Num: FP16 99.49; KIVI-2 97.80; CommVQ-2 93.39 (below KIVI-2); CommVQ-1 62.37.
- R.PK: CommVQ-2 100.00; CommVQ-1 99.15; VQLLM-1 82.37; KIVI-1 1.86.

**Table 3, p.8, GSM8K exact match:** FP16 76.27; KIVI-2 (3.00 bit) 73.69; VQLLM-2 52.69; CommVQ-2 76.04; KIVI-1 (2.00 bit) 2.20; VQLLM-1 1.67; CommVQ-1 (1.03 bit) 66.57. KVQuant is absent from this table.

**Table 4, p.8, LongBench average, other models:** Llama-2-7B: FP16 48.43, KIVI (3.00) 47.14, CommVQ (2.00) 47.27. Mistral-7B: FP16 53.40, KIVI 52.78, CommVQ 53.04.

**Table 5, p.9, latency per layer per token (ms), naive vs optimised:** 8K: 2.4 vs 0.4 (6.0x); 32K: 9.2 vs 1.1 (8.4x); 128K: 36.6 vs 3.8 (9.6x).

**Table 6, p.9, perplexity FP16 vs CommVQ-2:** FineWeb-Edu 10.17 vs 11.54 (+1.37); GSM-8K 5.67 vs 6.14 (+0.47); Repobench-p 2.20 vs 2.78 (+0.58); KV Retrieval 31.93 vs 32.72 (+0.79).

**Figure 2, p.8 (caption only):** NIAH; CommVQ-2 matches FP16; CommVQ-1 beats KIVI-1. No numbers in text.

**Figure 3, p.9 (prose):** H100-80GB; 120K context needs 60 GB at FP16 vs 20 GB with CommVQ 1-bit; at 32K context FP16 goes OOM at batch 8, CommVQ scales to batch 128.

**Table 7, p.14, codebook size:** value codebook 2.00 MB (1 bit) / 4.00 MB (2 bit); key codebook 2.75 MB / 5.25 MB. Compared with 256 MB each for keys and values at 128K context (p.13; the comparison is evidently per layer).

**Table 8, p.14, configuration:** N_c = 1024 / 2048; R = 11 / 21; N_c' = 64 / 64 for 1 bit / 2 bit; g = 64 (p.15).

**Table 9, p.14 (R = 1, equal avg. bit), key MSE layer 1:** g=8, N_c'=2: 0.2699; g=16, N_c'=4: 0.2011; g=32, N_c'=16: 0.1265; g=64, N_c'=64: 0.0906.

**Table 10, p.14 (avg. bit = 1):** g=8, N_c'=2, R=8: 0.0798; g=16, N_c'=4, R=8: 0.0790; g=32, N_c'=16, R=8: 0.0254; g=64, N_c'=64, R=11: 0.0095.

**Table 11, p.15, value-cache MSE layer 1:** 2 bit: asymmetric (KIVI-style) 0.00030 vs CommVQ 0.00014; 1 bit: 0.00380 vs 0.00027.

## Calibration setup and sensitivity

- Dataset: "a subset of the FineWeb-Edu dataset" (p.6, p.12). Number of samples, tokens and sequence length are NOT stated anywhere in the PDF. Table 11 says "a small subset".
- Both the gradient-trained encoder/value codebook and the EM key codebook use it.
- Only sensitivity evidence: Sec. 5.5 / Table 6 (p.9), domain shift measured by perplexity, 2-bit only. The in-domain gap (+1.37) is the largest of the four; the paper reads this as robustness. PPL differences across datasets with different base PPL are not directly comparable, and there is no 1-bit version of this table.
- Counter-evidence in the paper's own tables: R.KV (the same UUID data) drops from 55.20 to 12.20 at 2 bit and to 0.00 at 1 bit (Table 2, p.7), although PPL on it moves only +0.79. So PPL understates the task damage.
- No ablation over calibration set size, calibration dataset, or seeds. No error bars.

## 2 / 3 / 4 bits

- Only 1-bit and 2-bit are evaluated. No 3-bit or 4-bit result exists in the paper.
- 2 bit is near-lossless on LongBench (47.98 vs 48.05) and GSM8K (76.04 vs 76.27), but not on InfiniteBench (42.75 vs 48.67), mostly from R.KV.
- 1 bit: LongBench 44.94, GSM8K 66.57, InfiniteBench 36.76. Scalar baselines collapse.
- Baseline bit-widths are not matched: "KIVI-2" is 3.00 avg. bit and "KIVI-1" is 2.00; KVQuant-2 is 2.33, KVQuant-1 is 1.33 (computed per the baselines' own papers, p.6). So CommVQ-2 at 2.00 bits (47.98) is directly comparable to "KIVI-1" at 2.00 bits (16.70).
- Fig. 4 (p.14) is described as MSE decreasing monotonically with R at g = 64, N_c' = 64; values are not in the text.

## Cross-layer error, propagation

Nothing. Each layer's K and V are quantized independently with an MSE objective on that layer's own cache. Error analyses (Tables 9-11) use the first layer only. No output-aware or attention-aware loss, no measurement of how key/value error accumulates with depth or with generated length. Codebooks are presumably fitted on FP16 activations rather than on activations produced by already-quantized earlier layers; the PDF does not say.

## Compute cost

- Decoding: about (R+1)/2 times vanilla attention by the paper's own estimate (p.6), i.e. roughly 6x at 1 bit (R = 11) and 11x at 2 bit (R = 21). The paper calls this "minimal".
- Table 5 compares only naive vs optimised CommVQ. No latency against FP16, KIVI or KVQuant, and it is not stated which bit-width Table 5 uses.
- Training cost (GPU hours, iterations, EM convergence) is not reported. Encoding cost at prefill is not reported.
- Memory measured for 1 bit only (Fig. 3), with Triton kernels.

## Hidden assumptions and implementation tricks

- Requires RoPE. The key trick does not apply to absolute or learned position embeddings.
- Keys and values use different quantizers: values use the unconstrained additive codebook with a learned encoder; keys use the constrained commutative codebook with EM and nearest-centre assignment.
- The commutative constraint halves the key codebook's degrees of freedom (2 N_c' parameters define N_c'^2 centres); accuracy is recovered with residual rounds R.
- Sharing one code across g = 64 consecutive 2-D subvectors means 128 scalars share one code per round; it is unclear from the text how a single (a, b) index pair serves 64 different subspace codebooks other than each subspace having its own codebook indexed by the shared code.
- EM is unstable with 4096 centres (p.13). Fixes: soft assignment W_ij = softmax(-D_ij) (Eq. 34) and temperature annealing with exponential decay (Eq. 35), smooth early to avoid dead centres, sharp late.
- Baselines were re-run by the authors from official code. VQLLM settings: C = 256, K = 8 (2 bit), K = 4 (1 bit) (p.6).
- Whether recent tokens are kept in full precision (as in KIVI's residual window) is not stated.

## Buried in appendices

- A.2 (p.13): the admission that codebook learning "would frequently fail to optimize" without soft assignment and annealing.
- A.3 (p.13-14): codebook memory, constant in context length.
- A.4 (p.14): at fixed 1 bit, larger g with larger N_c' is far better (MSE 0.0798 to 0.0095), at higher compute.
- A.5 (p.15): MSE advantage over asymmetric quantization is about 2x at 2 bit and about 14x at 1 bit, value cache, layer 1 only.

## Contradictions and inconsistencies

- With other work, as the paper states: VQLLM's residual VQ has a "relatively modest" compression rate and high decode overhead (p.2); scalar methods fail at 1 bit. The paper states no other explicit contradiction.
- Internal: p.6 says "LLaMA-2-8B" and "Mistral-8B"; Sec. 5.4 and Table 4 (p.8) say LLaMA-2-7B and Mistral-7B-v0.3.
- Abstract says 2-bit is near-lossless; Table 2 shows a 5.9-point InfiniteBench drop.
- Sec. 5.5 concludes robustness to UUID data from PPL while Table 2 R.KV shows failure on that task.
- "2.63% higher" style claims (p.7-8) are absolute score points, not relative percentages.

## Limitations and open questions

- No 3/4-bit points, so no rate-distortion curve against scalar methods where they are strong.
- Calibration size and sequence length unreported; no calibration-size or dataset ablation.
- Exact-recall tasks (R.KV, R.Num) degrade most; suggests the MSE objective loses fine token identity.
- Layer-1-only error analysis; no depth profile, no error propagation study.
- No end-to-end throughput vs FP16; decode overhead grows with R, so 2 bit costs about twice 1 bit.
- No combination with token eviction or weight quantization (the former is suggested as orthogonal, p.2).
- One model family size (7-8B), single runs.
