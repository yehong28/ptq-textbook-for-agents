# AdpQ: A Zero-shot Calibration Free Adaptive Post Training Quantization Method for LLMs

- **Authors:** Alireza Ghaffari (1,2), Sharareh Younesian (1), Vahid Partovi Nia (1), Boxing Chen (1), Masoud Asgharian (2)
- **Affiliations:** (1) Huawei Noah's Ark Lab, Montreal Research Center; (2) Department of Mathematics and Statistics, McGill University
- **Venue/date as printed:** "Preprint. Under review." arXiv:2405.13358v1 [cs.CL], 22 May 2024 (p.1)
- **PDF file:** `ptq/inbox/pdf/AdpQ.pdf` (13 pages). Title on page 1 matches the filename.
- **Source read:** `ptq/inbox/text/AdpQ.txt` (page-marked text, 13 page markers; page count confirmed against the PDF with pypdf).

## Read coverage

- Pages 1-13 of 13 read in full: main text (pp.1-9), references (pp.9-12), Appendix A.1-A.5 (pp.12-13).
- Figure 1 (p.4) seen only as extracted text labels (no image inspection). Equations were extracted in a line-broken form; I reconstructed them below, and flag where reconstruction involved judgement.
- Tables 1-6 extracted as one cell per line; row/column assignment below is reconstructed from the order of cells. Values were cross-checked against the average-bit formula (Eq. 14) where possible. No table was unreadable.

## Core problem

Calibration-based PTQ (OPTQ/GPTQ, SpQR, AWQ, SmoothQuant) costs time, raises privacy concerns, and can be seen as a form of fine-tuning (p.1). AdpQ claims a zero-shot, calibration-free weight-only PTQ that (a) picks "outlier" (salient) weights from the weight tensor alone via Adaptive LASSO soft-thresholding, (b) quantizes outliers and non-outliers separately with their own scales so no FP16 weights remain (SpQR keeps outliers in FP16), and (c) is justified as bounding the KL divergence between original and quantized weight distributions (pp.1-3).

Authors' stated premise (p.2): "the information of activations is somehow encoded in the weights."

## Mathematics

### Adaptive LASSO objective (Eq. 1, p.3)

$$\arg\min_{\hat W}\ \|WX-\hat WX\|_2^2+\lambda\sum_i\left|\frac{\hat w_i}{w_i}\right|$$

$X$ = layer input, $W$ = original weights, $\hat W$ = "quantized" weights, $\lambda$ = shrinkage factor. $\lambda=0$ recovers the OPTQ objective (p.3).

### Reduction to soft-thresholding (Eqs. 2-4, p.4)

Assume $XX^\top=bI$ (orthogonal inputs). Then

$$L = b\|W\|_2^2-2b\hat WW^\top+b\|\hat W\|_2^2+\lambda\sum_i\left|\frac{\hat w_i}{w_i}\right|$$

Dropping the constant: $L=\sum_i\big(-2bw_i\hat w_i+b\hat w_i^2+\lambda|\hat w_i/w_i|\big)$ (Eq. 3). Setting $\partial L/\partial\hat w_i=0$:

$$-2bw_i+2b\hat w_i+\frac{\lambda\,\mathrm{sign}(\hat w_i)}{|w_i|}=0\ \Rightarrow\ \hat w_i=\mathrm{sign}(w_i)\,\mathrm{ReLU}\!\left(|w_i|-\frac{\lambda'}{|w_i|}\right),\quad \lambda'=\frac{\lambda}{2b}\quad\text{(Eq. 4)}$$

(The intermediate derivative step is mine; the paper says "it is easy to see".)

**Reader's inference (not stated in the paper):** $\hat w_i\neq 0 \iff w_i^2>\lambda'$. So sweeping $\lambda'$ down until $\alpha$% of weights are non-zero selects exactly the top-$\alpha$% weights by magnitude within whatever scope the threshold is applied to. Under the orthogonality assumption the "Adaptive LASSO outlier detector" is therefore magnitude thresholding; the shrunk values $\hat w_i$ themselves are never used (Algorithm 1 quantizes the original outlier values with minmax). The paper does not say this explicitly and does not compare against plain top-|w| selection.

Remark 1 (p.4) justifies $XX^\top=bI$ by concentration of measure: high-dimensional random vectors tend to be orthogonal (refs [24], [25]). No empirical check of the assumption on real LLM activations is given.

### KL objective and Proposition 1 (pp.5-6)

Target (Eq. 5): $\arg\min_{\hat W}\|WX-\hat WX\|_2^2+\lambda D_{KL}(f_W\|f_{\hat W})$.

Assume $\hat w_i=w_i+\delta_i$, $\delta$ independent of $w$, so $f_{\hat W}=f_W*f_\delta$ (Eq. 6). Mean value theorem plus "$\sigma_\delta^2$ small" gives $f_{\hat W}(\hat w)\approx f_W(\hat w)-\mu_\delta f_W'(\hat w)$ (Eqs. 7-8), then $\ln(f_{\hat W}/f_W)\approx-\mu_\delta f'_W/f_W$ for small $|\mu_\delta|$ (Eq. 9). Plugging into KL:

$$D_{KL}(f_W\|f_{\hat W})\approx\mu_\delta\sum_i f_W'(\hat w_i)\quad\text{(Eq. 10)}$$

Taylor expansion around $w_i$:

$$D_{KL}\approx\mu_\delta\sum_i f'_W(w_i)+\mu_\delta\sum_i f''_W(w_i)(\hat w_i-w_i)\quad\text{(Eq. 11, Claim 1)}$$

Claim 2 (Eq. 12): with $|w_i|\le A$, $|f''_W(w_i)|\le B$,

$$\Big|\mu_\delta\sum_i f''_W(w_i)(\hat w_i-w_i)\Big|\le C\Big(\sum_i\Big|\frac{\hat w_i}{w_i}\Big|+1\Big),\quad C=|\mu_\delta|AB$$

Remark 3 (p.6): first term of Eq. 11 is constant, so the relative $\ell_1$ penalty is used as a surrogate for KL; hence Adaptive LASSO is "a proxy solution" to Eq. 5.

Observations on rigor (mine):
- Eq. 12 as extracted writes an equality between $|\mu_\delta\sum_i\cdot|$ and $|\mu_\delta|\sum_i|\cdot|$ before the inequality; that step should be $\le$.
- The "+1" sits inside the sum in the Claim 2 statement (p.5) but outside the sum in Eq. 12 (p.6) in the extracted text. Could be extraction; flagged, not resolved.
- The argument minimizes an upper bound on a first-order approximation, valid only for small $\mu_\delta,\sigma_\delta^2$, which is least true at 3 bits.
- If $\mu_\delta=0$ (unbiased rounding) the approximation of Eq. 10 gives $D_{KL}\approx0$ regardless of $\hat W$, so the bound carries no information in that case. The paper does not discuss this.

### Proposition 2 (pp.6-7)

Mixture model $f_W=\pi f_W^C+(1-\pi)f_W^O$ (C = non-outlier, O = outlier), same for $\hat W$. Claim (Eq. 13):

$$D_{KL}(f_W\|f_{\hat W})=-\mathrm{JSD}(f_W^C,f_W^O)+\big[\pi D_{KL}(f_W^C\|f_{\hat W})+(1-\pi)D_{KL}(f_W^O\|f_{\hat W})\big]$$

The bracket is called the "Jensen-Shannon centroid for quantized weights". Remark 4 (pp.6-7): the JSD term is intrinsic to the trained weights and is "the information loss should we decide not to separate the outlier weights". Remark 5: minimizing KL minimizes the centroid term.

Notes (mine): entropy is defined on p.6 as $H(f_X):=\sum f\ln f$ (no minus sign) and the proof line 4 as extracted writes $H(f_{\hat W})$ where $H(f_W^C)$ is expected. The identity itself is the standard mixture decomposition; the printed proof has sign/typo issues.

### Average bits (Eq. 14, p.7)

$$b_{avg}=\Big(b_C+\frac{2\times16}{g}\Big)(1-\alpha)+\Big(b_O+\log_2 g+\frac{2\times16}{g}\Big)\alpha$$

$g$ = group size, $\alpha$ = outlier fraction, $b_C,b_O$ = non-outlier/outlier bit-widths; scale and zero-point stored in FP16; each outlier costs $\log_2 g$ index bits (within-group position) instead of a 1-bit-per-weight mask.

My check with $g=128$: $(b_C,b_O,\alpha)=(4,4,8\%)\to4.81$; $(4,4,6\%)\to4.67$; $(4,4,5\%)\to4.60$; $(3,4,9\%)\to3.97$; $(3,4,8\%)\to3.89$; $(3,3,10\%)\to3.95$. All match the printed Avg Bits, so entries printed as "α = 10%" with no $b_O$ imply $b_O=3$.

Consequence: outliers cost about $b_O+7.25$ bits each at g128, so every 1% of outliers adds about 0.07-0.08 bits. AdpQ at "4-bit" is 4.60-4.81 bits and at "3-bit" is 3.89-3.97 bits.

## Algorithm (Algorithm 1, p.4; Fig. 1, p.4; Section 5 p.7)

```
Input: layer weight tensor W, outlier percentage alpha, group size g (=128),
       bit-widths b_C (non-outliers), b_O (outliers)
1. Start with lambda' >> 0 in  w_hat = sign(w) * ReLU(|w| - lambda'/|w|)   # all zero
   Decrease lambda' until alpha% of entries are non-zero -> outlier set O
2. Row-wise groups of size g:
     non-outliers: (optionally clip to 90-95% range at 3-bit) -> minmax quantize to b_C bits
     outliers:     minmax quantize to b_O bits, with a separate scale/zero-point
   Store per-outlier within-group index (log2 g bits); scales/zero-points in FP16
3. Reconstruct W_hat from the two quantized sets
```

No weight updates, no Hessian, no activations. Whether the $\lambda'$ threshold is applied per layer or per group is not stated (Algorithm 1 input is the "Layer weight tensor"; Fig. 1 labels "Group size = 128"). Search procedure for $\lambda'$ (step size, bisection) is not given. No code link.

## Empirical numbers

### Table 1, p.7: quantization time (s), 4-bit only

| Model | AWQ g128 (4.25 b) | SpQR (4.63 b) | AdpQ |
|---|---|---|---|
| LLaMA-7B | 838 | 10901 | 57 (g128, α=8%, 4.81 b) |
| LLaMA-13B | 1608 | 20502 | 116 (g128, α=6%, 4.67 b) |
| LLaMA-30B | 3740 | 24069 | 470 (g128, α=5%, 4.60 b) |

Hardware: single NVIDIA V100-32G (A.4, p.12). Ratios (mine): vs AWQ 14.7x, 13.9x, 8.0x; vs SpQR 191x, 177x, 51x. So the "at least 10x" vs AWQ (abstract, p.7) does not hold for 30B (8.0x), and "100x" vs SpQR does not hold for 30B (51x); the conclusion (p.9) softens to "almost a 10x". GPTQ/OPTQ time is not reported.

### Table 2, p.8: Code-Llama, HumanEval / MBPP (pass@1, pass@10)

| Model | Method | Avg bits | HE p@1 | HE p@10 | MBPP p@1 | MBPP p@10 |
|---|---|---|---|---|---|---|
| Code-Llama-7B | FP16 | 16.00 | 29.63 | 59.84 | 25.87 | 63.52 |
| | RTN g128 | 4.25 | 30.13 | 57.97 | 28.26 | 62.42 |
| | SpQR | 4.63 | 29.94 | 57.40 | 27.59 | 61.78 |
| | AdpQ g128 α=5% | 4.60 | 30.34 | 58.60 | 28.03 | 62.55 |
| Code-Llama-13B | FP16 | 16.00 | 34.79 | 66.50 | 30.17 | 67.51 |
| | RTN g128 | 4.25 | 33.70 | 65.88 | 29.63 | 66.00 |
| | SpQR | 4.63 | 34.19 | 65.69 | 29.74 | 66.20 |
| | AdpQ g128 α=6% | 4.67 | 34.79 | 66.02 | 31.36 | 66.82 |

Only 4-bit. RTN at 4.25 bits is within noise of everything else and beats SpQR on 7B.

### Table 3, p.8: zero-shot (ARC-c, ARC-e, HellaSwag, Winogrande, PIQA), Avg column

| Model | FP16 | RTN 4.25 | SpQR 4-bit | AdpQ 4-bit | SpQR 3-bit | AdpQ 3-bit |
|---|---|---|---|---|---|---|
| LLaMA-7B | 64.54 | 64.39 | 64.45 (4.63) | 64.59 (4.81, α=8%) | 63.77 (3.96) | 64.23 (3.97, α=9%, bO=4) |
| LLaMA-13B | 67.19 | 66.82 | 66.92 (4.63) | 66.84 (4.67, α=6%) | 66.52 (3.97) | 66.82 (3.95, α=10%) |
| LLaMA-30B | 70.73 | 70.10 | 70.10 (4.63) | 70.13 (4.60, α=5%) | 69.78 (3.89) | 69.95 (3.89, α=8%, bO=4) |
| LLaMA-2-7B | 64.83 | 64.46 | 64.66 (4.63) | 64.88 (4.81, α=8%) | 64.08 (3.96) | 64.34 (3.95, α=10%) |
| LLaMA-2-13B | 67.88 | 67.61 | 67.79 (4.63) | 67.87 (4.67, α=6%) | 66.94 (3.97) | 66.79 (3.95, α=10%) |

Per-task values are in the table on p.8 (not all copied here). Text claim (p.8) "AdpQ outperforms SpQR in both 4-bit and 3-bit" is contradicted by its own table for LLaMA-13B 4-bit (66.84 vs 66.92) and LLaMA-2-13B 3-bit (66.79 vs 66.94). No 3-bit RTN or AWQ rows in this table. No seeds/error bars; differences are 0.1-0.5 points.

### Table 4, p.9: perplexity (WikiText2 / C4)

4-bit:

| Model | FP16 | RTN 4.25 | AWQ 4.25 | SpQR 4.63 | AdpQ |
|---|---|---|---|---|---|
| LLaMA-7B | 5.67 / 7.08 | 5.96 / 7.37 | 5.78 / 7.21 | 5.73 / 7.13 | 5.78 / 7.22 (4.81, α=8%) |
| LLaMA-13B | 5.09 / 6.61 | 5.25 / 6.75 | 5.18 / 6.70 | 5.13 / 6.64 | 5.15 / 6.67 (4.67, α=6%) |
| LLaMA-30B | 4.10 / 5.98 | 4.23 / 6.10 | 4.21 / 6.05 | 4.14 / 6.01 | 4.16 / 6.04 (4.60, α=5%) |
| LLaMA2-7B | 5.47 / 6.97 | 5.72 / 7.24 | 5.60 / 7.12 | 5.52 / 7.03 | 5.60 / 7.12 (4.81, α=8%) |
| LLaMA2-13B | 4.88 / 6.47 | 4.98 / 6.59 | 4.97 / 6.56 | 4.92 / 6.51 | 4.93 / 6.52 (4.67, α=6%) |

3-bit:

| Model | RTN 3.25 | AWQ 3.25 | SpQR (bits) | AdpQ (bits, setting) |
|---|---|---|---|---|
| LLaMA-7B | 7.01 / 8.62 | 6.35 / 7.81 | 5.87 / 7.28 (3.98) | 6.07 / 7.51 (3.97, α=9%, bO=4) |
| LLaMA-13B | 5.88 / 7.50 | 5.52 / 7.07 | 5.22 / 6.72 (3.97) | 5.32 / 6.81 (3.97, α=9%, bO=4) |
| LLaMA-30B | 4.88 / 6.59 | 4.61 / 6.35 | 4.25 / 6.08 (3.90) | 4.31 / 6.15 (3.89, α=8%, bO=4) |
| LLaMA2-7B | 6.66 / 8.40 | 6.24 / 7.81 | 5.66 / 7.18 (3.98) | 5.83 / 7.37 (3.97, α=9%, bO=4) |
| LLaMA2-13B | 5.52 / 7.18 | 5.32 / 6.95 | 5.01 / 6.60 (3.96) | 5.05 / 6.66 (3.97, α=9%, bO=4) |

Text (p.9): AdpQ "outperforms AWQ and RTN consistently" and "closely follow[s]" SpQR. Caveats from the table itself:
- 4-bit: AdpQ ties AWQ on LLaMA-7B Wiki2 (5.78), is worse on C4 (7.22 vs 7.21), and ties on LLaMA2-7B (5.60 / 7.12), while using 4.81 vs 4.25 bits. So "consistently outperforms AWQ" is not strictly true at 4-bit for 7B.
- 3-bit: AdpQ beats AWQ/RTN but at 3.89-3.97 bits vs 3.25, about 0.7 bits more. Not iso-bit.
- SpQR is better than AdpQ in every perplexity cell of Table 4 at near-equal bits (3-bit gaps on Wiki2: 0.20, 0.10, 0.06, 0.17, 0.04).

### Table 6, p.13 (Appendix A.5): 4-bit OPT and Falcon perplexity (Wiki2 / C4)

| Model | FP16 | RTN 4.25 | AWQ 4.25 | SpQR (bits) | AdpQ (bits, α) |
|---|---|---|---|---|---|
| OPT-6.7B | 10.86 / 11.74 | 11.15 / 12.31 | 10.95 / 11.86 | 10.91 / 11.78 (4.63) | 10.86 / 11.99 (4.67, 6%) |
| OPT-13B | 10.13 / 11.20 | 10.30 / 11.51 | 10.29 / 11.28 | 10.22 / 11.27 (4.27) | 10.20 / 11.31 (4.67, 6%) |
| OPT-30B | 9.55 / 10.69 | 9.94 / 10.94 | 9.61 / 10.74 | 9.55 / 10.71 (4.63) | 9.64 / 10.79 (4.60, 5%) |
| Falcon-7B | 6.59 / 9.50 | 6.79 / 9.79 | n/a | 6.64 / 9.58 (4.44) | 6.69 / 9.63 (4.53, 4%) |
| Falcon-40B | 5.23 / 7.76 | 5.31 / 7.88 | n/a | 5.26 / 7.79 (4.46) | 5.27 / 7.81 (4.60, 5%) |

On OPT C4, AdpQ (4.60-4.67 bits) is worse than AWQ (4.25 bits) for all three sizes (11.99 vs 11.86; 11.31 vs 11.28; 10.79 vs 10.74), and worse on OPT-30B Wiki2 (9.64 vs 9.61). This contradicts the main-text "outperforms AWQ ... consistently" and is not discussed. SpQR avg bits for OPT-13B is printed as 4.27 (others 4.63); unexplained, possibly a typo. No AWQ rows for Falcon. No 3-bit OPT/Falcon.

## Calibration setup and calibration sensitivity

- AdpQ: none. A.1 (p.12): fully deterministic, no seed sensitivity, "robust toward randomness in data selection".
- Baselines (A.2, p.12): SpQR uses 128 random samples of length 2048 from RedPajama (LLaMA 1/2, Code-Llama), C4 (OPT), RefinedWeb (Falcon), following the official SpQR pipeline. AWQ uses 128 samples from "a small subset of Pile" per the AWQ implementation; sequence length for AWQ not stated.
- SpQR config (Table 5, p.12): group size 16, weight bits 4 or 3, scales/zeros 3 bits, outlier threshold 0.2 (4-bit; all models) and 0.25-0.28 (LLaMA 3-bit).
- Calibration-sensitivity evidence: only indirect. Table 2 (p.8): SpQR calibrated on RedPajama underperforms RTN on Code-Llama-7B (HE p@10 57.40 vs 57.97; MBPP p@1 27.59 vs 28.26; MBPP p@10 61.78 vs 62.42), which the authors read as "if calibration data does not have the same nature as the task, using calibration data decreases the performance". There is no controlled experiment (no SpQR calibrated on code, no sweep over calibration set, sample count, or seed), and the gaps are under 1 point with no variance estimate. So the claim is a hypothesis from one comparison.

## 2 / 3 / 4 bits

- **4-bit** (4.60-4.81 b incl. outlier overhead): essentially at parity with SpQR and AWQ; RTN-g128 is already close to FP16 (e.g. LLaMA-13B Wiki2 5.25 vs 5.09), so there is little room to differentiate. α chosen per model: 8% (7B), 6% (13B), 5% (30B), 4-5% (Falcon).
- **3-bit** (3.89-3.97 b): requires more outliers (8-10%), $b_O=4$ in most reported settings, plus clipping non-outliers to a 90-95% range (p.7). Gap to SpQR widens (Table 4). The "3-bit" label is closer to 4 bits per weight.
- **2-bit:** no results anywhere in the paper. BiLLM [6] is cited only in passing (p.2).
- No ablation over α, $b_O$, clipping ratio, or group size. No results without outlier separation other than the RTN rows.
- Inconsistency: Table 3 reports 3-bit LLaMA-13B / LLaMA-2-7B / LLaMA-2-13B with α=10% (3.95 b, implies bO=3) while Table 4 reports the same models with α=9%, bO=4 (3.97 b). Zero-shot and perplexity numbers for these models therefore come from different quantized checkpoints.

## Cross-layer / cross-block error, error propagation

Nothing. The method is strictly per-layer, per-weight, with no activation statistics, no sequential propagation of quantized inputs, and no block-level objective. The layer-output term $\|WX-\hat WX\|_2^2$ disappears after the $XX^\top=bI$ assumption. No per-layer error analysis is reported. The theoretical object is the marginal weight distribution $f_W$, which ignores weight position and inter-layer structure entirely.

## Compute cost

Table 1 (above): 57 s / 116 s / 470 s for LLaMA-7B / 13B / 30B on a single V100-32G. Evaluation with LM Evaluation Harness used 8x V100-32G for 30B models (A.4, p.12). No memory figures, no inference-speed or decoding-overhead measurements for the outlier-index format.

## Hidden assumptions and implementation tricks

- $XX^\top=bI$ (isotropic inputs) is what removes all data dependence. It is the opposite of the premise of GPTQ/AWQ/SpQR, which exploit anisotropy of $XX^\top$. Justified only by a concentration-of-measure remark (p.4).
- Under that assumption selection reduces to magnitude ranking (my inference above).
- Quantization error assumed independent of weights with small mean and variance (p.5).
- Row-wise group quantization with g=128 is used throughout (p.7); stated only at the start of Section 5.
- Clipping non-outliers at 90-95% for 3-bit (p.7) is a separate trick that the authors say gives "similar accuracy compared to increasing the outlier ratio"; no numbers given. Which exact ratio per model is not reported.
- α and $b_O$ are tuned per model and per bit-width with no stated selection rule; selection without data implies tuning on the evaluation metrics, though the paper does not say how they were chosen.
- Outlier index stored as within-group position ($\log_2 g$ = 7 bits); unstructured sparse format, no discussion of inference kernels.
- SpQR baseline uses group size 16 with 3-bit scales/zeros, AdpQ uses g128 with FP16 scales/zeros; compared at matched average bits only.
- RTN implemented on top of the AWQ codebase (A.3).
- "Zero-shot" here means data-free PTQ, not zero-shot evaluation.

## Buried in the appendix

- A.2/Table 5 (p.12): SpQR 3-bit outlier threshold range 0.25-0.28, i.e. tuned per model to land at 3.89-3.98 bits.
- Table 6 (p.13): OPT results where AdpQ loses to AWQ on C4 despite more bits; OPT-13B SpQR at 4.27 bits; Falcon results with α=4-5%.
- A.4 (p.12): all timings are on V100.
- A.1 (p.12): determinism is presented as "the main advantage".

## Contradictions with other work stated by the paper

- Against calibration-based PTQ in general: "there is no need for complex calibration-based methods" (p.8); calibration "can be seen as a fine-tuning step" (p.1).
- Against SpQR/AWQ: these keep outliers in floating point; AdpQ quantizes them (p.2). (The paper states this of "other state-of-the-art methods".)
- Claims calibration hurts when calibration data mismatches the task (Table 2, p.8).
- Claims to be the first quantization method "studied from an information-theoretic perspective" (p.2).
- GPTQ is referred to as "OPTQ" throughout (ref [3]).

## Limitations and open questions (mine unless noted)

- The paper has no limitations section.
- No comparison against plain top-α magnitude outlier selection, which the soft-threshold appears to be equivalent to.
- No iso-bit comparison with AWQ/RTN at 3 bits (3.9 vs 3.25 b). No GPTQ baseline in any table.
- No 2-bit, no activation quantization, no models beyond LLaMA-1/2, Code-Llama, OPT, Falcon.
- No ablations (α, $b_O$, clipping, g) and no variance estimates for task accuracy.
- Speed claims (10x / 100x) are not met on LLaMA-30B by the paper's own Table 1.
- The KL argument works on the marginal weight histogram and on a bound that vanishes for unbiased rounding; it does not explain why magnitude-selected outliers matter for layer outputs.
- Open: does the method hold up where RTN-g128 is not already near-lossless (below 3 bits, smaller models)? Does the unstructured outlier index format have acceptable inference cost?
- Is the Table 2 result evidence of calibration mismatch, or noise? Needs SpQR calibrated on code data and multiple seeds.

## Provenance

Everything above is from the PDF text unless marked as mine/reader's inference. Nothing in this note is [FROM MEMORY].
