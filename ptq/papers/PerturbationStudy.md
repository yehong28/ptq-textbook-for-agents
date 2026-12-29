# What Makes Quantization for Large Language Models Hard? An Empirical Study from the Lens of Perturbation

- **File:** `ptq/inbox/pdf/PerturbationStudy.pdf` (title on p.1 matches the filename's intent)
- **Authors:** Zhuocheng Gong (1), Jiahao Liu (2), Jingang Wang (2), Xunliang Cai (2), Dongyan Zhao (1,4, corresponding), Rui Yan (3, corresponding)
- **Affiliations:** (1) Wangxuan Institute of Computer Technology, Peking University; (2) Meituan; (3) Gaoling School of AI, Renmin University of China; (4) State Key Laboratory of Media Convergence Production Technology and Systems
- **Venue/date:** AAAI copyright line, "Copyright (c) 2024, Association for the Advancement of Artificial Intelligence" (p.1). arXiv:2403.06408v1 [cs.LG], 11 Mar 2024 (p.1 margin stamp).

## Read coverage

- Source read: `ptq/inbox/text/PerturbationStudy.txt` (page-marked), all 8 pages, in full. PDF page count confirmed as 8 with pypdf.
- Pages 1-7 main text, page 8 references. **The paper has no appendix.**
- Figures were read through captions and surrounding text only (no page rendering available: pdftoppm missing). Bar heights in Figures 1, 4, 5 and the curve in Figure 3 were NOT read; the paper gives no numeric values for them in the text.
- Tables 1-3 extracted one cell per line; I re-assembled them by column count (14 model columns in Table 1). See the caveats under each table.

## Core problem

Why zero-shot (no calibration data) round-to-nearest uniform PTQ degrades LLMs unevenly across model families, sizes, and W/A settings. The paper models quantization as an additive perturbation on weights and activations, then substitutes controlled artificial perturbations to find which properties of the perturbation matter. Conclusion: perturbation should scale with value magnitude (small values are sensitive, large values tolerant), and clipping is very harmful. A simple non-uniform (cube-root companding) quantizer is proposed as a validation.

## Mathematics

Uniform quantization (Eq. 1-3, p.3):

$$X_Z = Q(X), \qquad \tilde X = Q^{-1}(X_Z)$$

$$Q_{\text{uni}}(X) = \operatorname{clip}\!\left(\left\lfloor \frac{X}{\alpha}\cdot 2^{b} \right\rceil + z;\; 0,\; 2^{b}-1\right)$$

$$Q^{-1}_{\text{uni}}(X_Z) = (X_Z - z)\cdot \alpha / 2^{b}$$

with bit-width $b$, scale factor $\alpha$, zero-point $z$. (The fraction in Eq. 2 is garbled in extraction; the form above is my reconstruction from the fragments "X / alpha . 2^b" and Eq. 3.)

Lens of perturbation (Eq. 4, p.3): $X = \tilde X + \Delta$.

Scale factor (p.4): zero-shot default $\alpha_{\max} = \max(|X|)$, used throughout "unless otherwise specified". $\alpha > \max|X|$ wastes integer range; $\alpha < \max|X|$ clips. Figure 2 (p.3) is a 4-bit toy example with $\alpha$ at x3.00, x1.78 (= max|X|), x0.80.

Derivation the paper leaves implicit (my step, not printed): ignoring clipping, step size is $s = \alpha/2^{b}$ and rounding error is bounded $|\delta_i| \le s/2$ for every element regardless of $|x_i|$. Hence (1) $\|\Delta\|_2$ grows with $\alpha$ and (2) $|\delta_i|$ is independent of $|x_i|$. These are exactly the paper's two observations (p.4, "Uniform Quantization under the Lens of Perturbation"). With outliers, $\alpha_{\max}$ is large, so every small value gets an absolute error set by the outlier.

Artificial perturbations (p.4):

- Gaussian $\Delta_G \sim \mathcal N(\mu,\sigma^2)$
- Uniform $\Delta_U \sim \mathcal U(-c,c)$
- Rademacher $\Delta_R$: constant size, random sign
- Positively correlated $\Delta_{M+}$: $\delta \propto |x|$
- Negatively correlated $\Delta_{M-}$: $\delta \propto (|x|+\epsilon)^{-1}$
- Clipping $\Delta_C$ (p.5): values above $\mu_X + k\sigma_X$ clipped to the threshold, $k \in \{3,5,10\}$

Fairness control: $\|\Delta\|_2$ matched to that of W8A8 uniform quantization "for each matrix being quantized" (p.5); Figure 4 caption phrases it as "same variance".

Non-uniform quantizer (p.7, Figure 6 on p.6): $f(x) = x^{1/3}$ applied before scaling/rounding, $f^{-1}$ after de-scaling:

$$\tilde x = f^{-1}\!\big(Q^{-1}_{\text{uni}}(Q_{\text{uni}}(f(x)))\big), \qquad f(x)=x^{1/3},\; f^{-1}(y)=y^{3}$$

Why this gives magnitude-proportional error (my derivation, not printed): if $y=f(x)$ carries uniform error $\varepsilon$ with $|\varepsilon|\le s/2$, then $\delta x \approx (f^{-1})'(y)\,\varepsilon = 3y^{2}\varepsilon = 3|x|^{2/3}\varepsilon$. So $|\delta x| \propto |x|^{2/3}$: sublinear but increasing in $|x|$, i.e. a $\Delta_{M+}$-like profile, with dense bins near zero. It also compresses the dynamic range ($\max|y| = \max|x|^{1/3}$), so absmax scaling needs no clipping.

## Algorithm (pseudocode)

The paper gives only the Figure 6 block diagram. Reconstruction:

```
# Non-uniform (companded) zero-shot quantization, per tensor/channel
def quantize(X, b):
    Y     = sign(X) * |X|**(1/3)          # nonlinear          [sign handling: my assumption]
    alpha = max(|Y|)                      # absmax, zero-shot, no calibration
    Y_Z   = clip(round(Y / alpha * 2**b) + z, 0, 2**b - 1)   # Eq. 2
    return Y_Z, alpha, z

def dequantize(Y_Z, alpha, z, b):
    Y_hat = (Y_Z - z) * alpha / 2**b      # Eq. 3
    return Y_hat**3                       # nonlinear^-1

# Perturbation probe (p.4-5)
for each quantized matrix X (weights and activations, simulating W8A8):
    D_q   = X - dequant(quant(X, 8))
    D_art = sample(kind in {G, U, R, M+, M-}); rescale so ||D_art||_2 == ||D_q||_2
    X    <- X + D_art
evaluate on Lambada; 4 seeds
```

Granularity: W4A16 is stated as channel-wise for weights (Figure 1 caption, p.2). Granularity for activations and for the non-uniform method is not stated.

## Empirical numbers

### Figure 1 (p.2)
Lambada accuracy of W8A8 and W4A16 uniform quantization across BLOOM, OPT, LLaMA, 350M to 66B. Text claims (p.1): BLOOM and LLaMA more robust, OPT more sensitive; scale matters; activation quantization has a large effect. No numbers in text beyond Table 1.

### Figure 4 (p.5)
Lambada, BLOOM-560M / BLOOM-3B / LLaMA-7B / LLaMA-13B, perturbations at W8A8-matched intensity, 4 random seeds. Qualitative findings only (p.5):
- Distribution type (Gaussian / uniform / Rademacher) has little effect.
- $\Delta_{M+}$ "exhibits a dominant advantage over all perturbations on all models".
- $\Delta_{M-}$ "almost completely destroys performance".
- BLOOM: artificial perturbations perform similarly to real uniform quantization. LLaMA: artificial perturbations cause "a significant loss in performance" relative to it.

### Figure 5 (p.5)
Clipping at $\mu+k\sigma$, $k\in\{10,5,3\}$; Lambada accuracy (left) and averaged Wikitext-2/C4 perplexity (right). Caption: even at $k=3$, "on average, only less than 0.1% of values are affected". Text: clipping is considerably worse than regular perturbations; LLaMA more vulnerable to clipping than BLOOM (p.6). No numeric values.

### Table 1 (p.6) - uniform vs non-uniform

Columns: BLOOM 560M / 1.1B / 3B / 7.1B | OPT 350M / 1.3B / 6.7B / 13B / 30B / 66B | LLaMA 7B / 13B / 30B / 65B. Perplexity uses only the first 2000 samples of Wikitext-2 and C4 (caption).

**Wikitext-2 ppl**

| Method | W/A | B-560M | B-1.1B | B-3B | B-7.1B | O-350M | O-1.3B | O-6.7B | O-13B | O-30B | O-66B | L-7B | L-13B | L-30B | L-65B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 16/16 | 19.36 | 24.33 | 11.83 | 10.32 | 15.89 | 11.35 | 8.84 | 8.32 | 7.93 | 7.14 | 19.7 | 13.3 | 10.3 | 10.18 |
| Uniform | 4/16 | 24.19 | 29.97 | 13.41 | 11.45 | 15.95 | 11.34 | 8.86 | 8.30 | 7.93 | 8.65 | 25.05 | 14.98 | 11.78 | 11.42 |
| Non-uniform | 4/16 | 22.02 | 27.67 | 12.87 | 10.98 | 15.89 | 11.35 | 8.84 | 8.30 | 7.93 | 7.14 | 20.92 | 15.55 | 11.03 | 11.29 |
| Uniform | 8/8 | 26.14 | 36.88 | 14.98 | 15.64 | 18.28 | 12.2 | 18.83 | 3300 | 1328 | 2254 | 100.81 | 52.41 | 57.91 | 26.88 |
| Non-uniform | 8/8 | 19.78 | 24.42 | 11.90 | 10.36 | 15.95 | 11.51 | 8.86 | 8.34 | 7.93 | 7.38 | 22.28 | 16.14 | 12.62 | 15.13 |
| Uniform | 4/8 | 33.31 | 44.56 | 17.28 | 17.52 | 18.33 | 12.16 | 18.58 | 3352 | 1262 | 2379 | 453.05 | 75.81 | 711 | 1095 |
| Non-uniform | 4/8 | 22.67 | 27.72 | 12.91 | 11.03 | 15.92 | 11.49 | 8.86 | 8.32 | 7.93 | 7.38 | 21.02 | 15.58 | 11.07 | 12.01 |

**C4 ppl**

| Method | W/A | B-560M | B-1.1B | B-3B | B-7.1B | O-350M | O-1.3B | O-6.7B | O-13B | O-30B | O-66B | L-7B | L-13B | L-30B | L-65B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 16/16 | 27.83 | 22.98 | 18.08 | 15.83 | 22.94 | 16.20 | 12.91 | 12.38 | 11.78 | 9.57 | 7.67 | 7.14 | 6.50 | 6.12 |
| Uniform | 4/16 | 34.22 | 27.41 | 20.56 | 17.52 | 22.98 | 16.20 | 12.95 | 12.38 | 11.78 | 10.25 | 9.12 | 7.94 | 7.09 | 6.83 |
| Non-uniform | 4/16 | 31.84 | 25.39 | 19.55 | 16.75 | 22.98 | 16.20 | 12.91 | 12.38 | 11.78 | 10.21 | 8.23 | 7.56 | 6.79 | 6.34 |
| Uniform | 8/8 | 34.84 | 35.81 | 21.59 | 20.64 | 26.88 | 17.94 | 98.88 | 6116 | 2790 | 4931 | 20.05 | 18.00 | 19.36 | 18.22 |
| Non-uniform | 8/8 | 28.33 | 23.08 | 18.14 | 15.89 | 22.98 | 16.42 | 12.95 | 12.40 | 11.78 | 10.21 | 7.68 | 7.16 | 6.52 | 6.13 |
| Uniform | 4/8 | 43.44 | 45.19 | 25.09 | 22.8 | 26.92 | 17.86 | 100.81 | 6116 | 2812 | 5191 | 39.09 | 28.94 | 30.39 | 28.05 |
| Non-uniform | 4/8 | 32.53 | 25.48 | 19.62 | 16.81 | 22.98 | 16.42 | 12.95 | 12.38 | 11.78 | 10.34 | 8.26 | 7.58 | 6.81 | 6.38 |

**Lambada accuracy** (the extracted table has NO 4/8 rows for Lambada, although the caption says W4A8 is evaluated)

| Method | W/A | B-560M | B-1.1B | B-3B | B-7.1B | O-350M | O-1.3B | O-6.7B | O-13B | O-30B | O-66B | L-7B | L-13B | L-30B | L-65B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 16/16 | 64.59 | 69.40 | 73.98 | 77.39 | 67.57 | 75.35 | 81.25 | 80.71 | 81.99 | 83.01 | 88.58 | 89.42 | 90.31 | 90.82 |
| Uniform | 4/16 | 58.08 | 65.00 | 72.85 | 76.69 | 63.50 | 59.01 | 75.19 | 77.28 | 69.89 | 41.01 | 85.77 | 87.06 | 88.09 | 88.77 |
| Non-uniform | 4/16 | 61.88 | 68.27 | 71.68 | 76.96 | 64.37 | 70.79 | 79.22 | 79.44 | 80.55 | 81.63 | 87.08 | 88.64 | 89.98 | 90.29 |
| Uniform | 8/8 | 59.77 | 61.90 | 68.62 | 66.87 | 64.61 | 72.91 | 41.75 | 5.38 | 3.37 | 0.84 | 86.03 | 84.10 | 65.00 | 80.45 |
| Non-uniform | 8/8 | 64.70 | 68.99 | 73.77 | 77.39 | 67.65 | 74.76 | 80.94 | 80.47 | 81.84 | 82.49 | 88.52 | 89.46 | 90.37 | 90.32 |

Table 1 caveats (transcription is cell-by-cell from one-value-per-line extraction; column assignment relies on 14 values per row, which held for every row):
- Odd values printed as-is, worth a visual check against the PDF: LLaMA Wikitext-2 full-precision 19.7 / 13.3 / 10.3 / 10.18 is far higher than LLaMA C4 (7.67 / 7.14 / 6.50 / 6.12) and far higher than the usual LLaMA Wikitext-2 numbers [FROM MEMORY: about 5.7 for LLaMA-7B at 2048 context]. The 2000-sample evaluation protocol is non-standard, so these numbers are not comparable to GPTQ/AWQ-paper tables.
- BLOOM-1.1B Wikitext-2 (24.33) is worse than BLOOM-560M (19.36), while on C4 the order is reversed (22.98 vs 27.83). Possible swapped cells in the source.
- OPT W4A16 Wikitext-2 uniform is 8.65 at 66B vs 7.14 full; non-uniform equals full precision to two decimals on several OPT sizes.
- Non-uniform is not always better: LLaMA-13B Wikitext-2 W4A16 15.55 vs uniform 14.98; BLOOM-3B Lambada W4A16 71.68 vs uniform 72.85.
- Non-uniform W4A8 is better than non-uniform W8A8 on LLaMA Wikitext-2 (21.02 vs 22.28 at 7B; 12.01 vs 15.13 at 65B), which is counter-intuitive and unexplained.

### Table 2 (p.6) - LLaMA-7B, W4A16

| Method | Wikitext-2 | C4 |
|---|---|---|
| Full precision 16/16 | 19.70 | 7.67 |
| Non-uniform (ours) | 20.92 | 8.23 |
| RTN (= uniform) | 25.05 | 9.12 |
| GPTQ | 21.09 | 8.48 |
| AWQ | 20.77 | 8.03 |

AWQ beats the proposed method on both datasets. No detail on how GPTQ/AWQ were run (calibration, group size).

### Table 3 (p.7) - LLaMA-7B 4-shot MMLU

| Method | Humanities | STEM | Social Sciences | Other | Avg. |
|---|---|---|---|---|---|
| Full prec. | 34.80 | 35.12 | 30.29 | 38.07 | 37.95 |
| Uniform | 31.63 | 34.13 | 27.55 | 33.38 | 33.92 |
| Non-uniform | 34.43 | 33.29 | 31.48 | 38.40 | 35.83 |

Caveat: bit setting for Table 3 is not stated. The "Avg." of the full-precision row (37.95) exceeds three of its four category scores, and the uniform row's Avg. (33.92) exceeds three of four as well, so either the column order in the printed header differs from the data or the average is weighted. Do not cite per-category numbers without checking the PDF visually.

## Calibration setup and calibration sensitivity

- **No calibration at all.** The setting is explicitly "zero-shot post-training uniform quantization ... requires no additional training or data" (p.1). Scale = absmax (p.4).
- The paper notes in passing that the scale factor is "usually ... computed by optimizing the performance of a few calibration samples" (p.4) but does not do this.
- No dataset, sample count, or sequence length for calibration exists. Activation quantization must therefore be dynamic (per-input absmax); this is implied, not stated.
- **No calibration-sensitivity evidence.** Nothing on number of samples, dataset choice, or seed variance of calibration. The only seed variation is 4 seeds of the artificial perturbation draws (Figure 4 caption).
- Relevance to a calibration-sensitivity chapter: indirect. The result that data-free companding reaches GPTQ/AWQ-level W4A16 perplexity on LLaMA-7B (Table 2) is a data-free reference point against which calibration-based gains can be measured.

## 2 / 3 / 4 bits

- **No 2-bit or 3-bit results anywhere.** Lowest weight bit-width is 4; lowest activation bit-width is 8. Settings: W4A16, W8A8, W4A8.
- At 4 bits (W4A16): uniform RTN is described as performing "well on most of the models and tasks" (p.7), with exceptions visible in Table 1 (OPT-66B Lambada 83.01 -> 41.01; OPT-1.3B 75.35 -> 59.01; LLaMA-7B Wikitext-2 19.7 -> 25.05).
- The failure the paper focuses on is activation quantization at 8 bits (OPT-13B and larger collapse to ppl in the thousands under W8A8 uniform), not low weight bit-width.
- Whether cube-root companding survives at 3 or 2 bits is untested. The dynamic-range argument suggests it should help more as bits fall, but there is no evidence here.

## Cross-layer / cross-block error interaction and propagation

- Only one sentence: LLMs have "billions of parameters and multiple layers, resulting in significant quantization error accumulation" (p.1). No measurement.
- No layer-wise analysis, no per-layer sensitivity, no block-wise reconstruction, no error-propagation experiment. Perturbations are applied to all quantized weights and activations at once; all metrics are end-to-end task metrics.
- Implicit link: the perturbation probe is an end-to-end test of which local error shapes the whole network tolerates, so it is evidence about propagated effect of a given per-tensor error profile, but layers are never isolated.

## Compute cost

- No runtime, GPU, or memory numbers reported.
- Perturbation experiments limited to four models "due to the high computational cost" (p.4).
- Method cost: zero calibration, but the nonlinear transform adds inference computation; the authors state it "only offers memory efficiency without computation efficiency" (p.7).

## Hidden assumptions and implementation tricks

- $f(x)=x^{1/3}$ for signed inputs: sign handling is not specified; odd-root with sign preservation is assumed.
- Granularity of the non-uniform quantizer (per-channel vs per-tensor) and for activations is not stated; only uniform W4A16 is said to be channel-wise (Figure 1 caption).
- Which tensors are quantized (which linear layers, whether attention matmul inputs, KV cache, embeddings, LayerNorm) is not stated.
- Activation scale must be computed dynamically per input given the zero-shot claim; static vs dynamic is not stated.
- Perturbation intensity matching is per matrix on $\|\Delta\|_2$ (p.5) vs "same variance" (Figure 4 caption); equivalent only for zero-mean perturbations.
- Gaussian mean $\mu$, uniform bound $c$, and $\epsilon$ in $\Delta_{M-}$ are not given.
- Perplexity uses the first 2000 samples only (Table 1 caption); context length is not stated.
- Non-uniform dequantized values are not on a uniform grid, so integer matmul kernels cannot be used directly.

## Findings buried in appendices

None: there is no appendix. Details that are easy to miss in the main text:
- Figure 5 caption: fewer than 0.1% of values are clipped even at $k=3$, yet the damage is severe.
- Table 1 caption: 2000-sample perplexity protocol.
- p.7: with non-uniform quantization the gap to full precision shrinks as model size grows, the opposite of the trend under uniform quantization.

## Contradictions with other work stated by the paper

- The paper states no explicit disagreement with a named work. It agrees with Dettmers and Zettlemoyer (2023) that 4-bit weight quantization "is not too hard" and with Xiao et al. (2023, SmoothQuant) and Bondarenko et al. (2021) on activation outliers.
- Self-described contrast (p.7): larger models are easier to quantize with the non-uniform method, "contrasts with observations made in uniform quantization, where model performance deteriorates as the model size grows".
- Tension I note (not stated by the paper): the conclusion "clipping should be avoided" sits against calibration-based clipping searches (e.g. AWQ's clip search, OmniQuant's learnable clipping [FROM MEMORY]) that report gains from clipping weights. The paper's clipping experiment clips at $\mu+k\sigma$ on weights and activations together without any compensating reduction in step size being credited, so it does not test the trade-off those methods exploit.

## Internal errors / typos in the paper

- p.5: the negatively correlated perturbation is written as $\Delta_{M+}$ (should be $\Delta_{M-}$).
- p.5: "Figure 3 illustrates the effect of clipping perturbations" should refer to Figure 5.
- p.4: an unfinished sentence, "the maximum value of the input tensor Smaller scale factors ...".
- Figure 6 sub-captions are labelled "(a) Uniform (b) Quantization (b) Non-uniform Quantization".
- Table 1: "69.40." with a stray period; "Wiketext-2".

## Limitations and open questions

- No 2/3-bit weights, no sub-8-bit activations.
- No calibration, so nothing on calibration sensitivity; no comparison of companding combined with GPTQ/AWQ-style calibration.
- Figures carry the main perturbation evidence without numbers; no error bars reported in text despite 4 seeds.
- No explanation of why LLaMA is far more sensitive than BLOOM to artificial perturbations at matched norm (flagged by the authors as warranting investigation, p.5).
- No layer-wise view: which layers or tensor types drive the OPT W8A8 collapse is not examined.
- The cube root is chosen "for simplicity"; no ablation over exponents or other companders (log, mu-law).
- Hardware cost of non-uniform dequantization is acknowledged but unquantified.
- Open question for our work: does the magnitude-proportional-error principle hold for the Hessian-weighted error (i.e. is the tolerance of large weights explained by small input-activation second moments), and does it persist under error compensation across layers?
