# Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models

- **PDF**: `ptq/inbox/pdf/TaskStratifiedScaling.pdf` (read via page-marked text `ptq/inbox/text/TaskStratifiedScaling.txt`)
- **Title on page 1**: "Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models" - matches the filename.
- **Authors (p.1)**: Chenxi Zhou, Pengfei Cao*, Jiang Li, Bohan Yu, Jinyu Ye, Jun Zhao, Kang Liu* (*corresponding)
- **Affiliations (p.1)**: School of Advanced Interdisciplinary Sciences, UCAS; Key Laboratory of Cognition and Decision Intelligence for Complex Systems, Institute of Automation, CAS; School of Artificial Intelligence, UCAS; College of Computer Science, Inner Mongolia University.
- **arXiv id / date (p.1 margin stamp)**: arXiv:2508.18609v4 [cs.CL], 21 Apr 2026.
- **Venue**: not printed in the PDF text. (Layout with a "Limitations" section looks ACL-style, but no venue is stated.)

## Read coverage

- 18 PDF pages, all read in full from the page-marked text: main text pp.1-9, references pp.9-11, Appendices A-D pp.12-15, Table 9 (all 293 configurations) pp.16-18.
- Figures 1-7 were read only as extracted axis labels and captions; curve shapes and point positions were NOT inspected visually. Anything about figure shapes below comes from the paper's prose, not from my reading of the plot.
- Tables 1-9 extracted cleanly (one cell per line); no garbling noticed.

## Core problem

Existing quantized-LLM scaling laws (Ouyang et al. 2024; Kumar et al. 2025; Xu et al. 2024) relate performance to model size, bit-width and training data only, and to aggregate performance only. This paper (a) adds two GPTQ hyperparameters, group size G and calibration set size Cb, as scaling variables, and (b) fits separate laws for three capability tiers: knowledge memorization (KM), application (KA), reasoning (KR). It is a purely empirical regression study on GPTQ; it proposes no new quantization algorithm.

## Mathematics

Setup (Sec. 3.2, p.3): PTQ maps W to B-bit $\hat W$ minimising $\lVert WX - \hat W X\rVert_F^2$ on calibration inputs X of set size $C_b$; group size G = number of weights sharing one scale/zero-point; N = non-embedding parameter count.

Baseline-adjusted accuracy (Eq. 2, p.5):

$$\mathrm{Acc}_{adj} = \frac{\mathrm{Acc} - \mathrm{Acc}_{random}}{1 - \mathrm{Acc}_{random}}$$

Scaling law (Eq. 1, p.4):

$$-\ln(\mathrm{Acc}_{adj}) = A_{task}\, N^{\alpha_{task}}\,(\log_2 B)^{\beta_{task}}\,(\log_2 C_b)^{\gamma_{task}}\, G^{\delta_{task}}$$

Linearised form fitted by OLS (Eq. 3, p.5):

$$\ln(-\ln \mathrm{Acc}_{adj}) = \ln A + \alpha \ln N + \beta \ln(\log_2 B) + \gamma \ln(\log_2 C_b) + \delta \ln G$$

Expected signs: $\alpha,\beta,\gamma<0$, $\delta>0$ (p.4).

Adjusted R^2 (Eqs. 4-5, p.12): $R^2_{adj} = 1 - (1-R^2)\frac{n-1}{n-p-1}$, reported in log space ($R^2_L$) and in original accuracy space ($R^2_O$).

Derivation notes (my own algebra, not in the paper):

- With $L = -\ln \mathrm{Acc}_{adj}$: $\partial \ln L/\partial \ln N = \alpha$ and $\partial \ln L/\partial \ln G = \delta$ are true elasticities.
- For the log-transformed variables, $\partial \ln L / \partial \ln C_b = \gamma / \ln C_b$ and $\partial \ln L/\partial \ln B = \beta/\ln B$. So $\gamma$ and $\beta$ are elasticities with respect to $\log_2 C_b$ and $\log_2 B$, not to $C_b$ and $B$; the paper's phrase "exponents ... understood as elasticities" (p.4) is loose for those two. The effective elasticity to $C_b$ shrinks as $1/\ln C_b$, which is the built-in diminishing return.
- Implied multiplicative change in L (my arithmetic from the fitted exponents):
  - $C_b$ 8 -> 1024 ($\log_2$: 3 -> 10): general $(10/3)^{-0.032}\approx 0.96$; 3-bit-only fit $(10/3)^{-0.103}\approx 0.88$; 2-bit ($\gamma\approx-0.58$) $\approx 0.50$.
  - G 32 -> 1024: general $32^{0.073}\approx 1.29$; 3-bit-only $32^{0.117}\approx 1.50$; 2-bit KM ($\delta\approx0.60$) $\approx 8.0$.
  - B 3 -> 4: general $(2/1.585)^{-1.067}\approx 0.78$; KR $(2/1.585)^{-1.356}\approx 0.73$.
- $\mathrm{Acc}_{adj} = \exp(-L)$, so a fixed fractional change in L moves accuracy most where L is of order 1 (mid-range accuracy) and little near saturation.

## Procedure (pseudocode)

```
for model in Qwen3 {0.6B, 1.7B, 4B, 8B, 14B}:                 # Fit set
    for B in {4, 3, 2}:
        for G in {32, 64, 128, 1024}:
            for Cb in {8, 32, 128, 1024}:
                Q = GPTQ(model, bits=B, group_size=G,
                         calib = Cb random C4 samples, seq_len 2048)   # GPTQModel library defaults
                eval Q on 14 benchmarks (lm-eval v0.4.9, mostly 5-shot)
    B=8: single config (G=128, Cb=128)
for each benchmark: Acc_adj = (Acc - Acc_random) / (1 - Acc_random)
aggregate Acc_adj per level (KM / KA / KR) and overall
drop configs with Acc_adj <= 0.01
exclude all 2-bit configs from the main fit (fitted separately, N >= 4B only)
OLS:  ln(-ln Acc_adj) ~ 1 + ln N + ln(log2 B) + ln(log2 Cb) + ln G     # statsmodels
report Adj R^2 (log space, original space), MAE, SE and 95% CI
validate: 6 Qwen3-32B configs (extrapolation in N); 42 Llama-3 configs (refit)
```

How per-benchmark scores are aggregated into a level score (mean of adjusted accuracies vs. adjusted mean) is not spelled out in the text.

## Experimental configurations (Table 9, pp.16-18)

- 293 configurations = 245 "Fit" (Qwen3 0.6B/1.7B/4B/8B/14B; each 1 x 8-bit + 16 x 4-bit + 16 x 3-bit + 16 x 2-bit = 49) + 6 "Val" (Qwen3-32B) + 42 "Gen" (Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B; 14 each).
- N values (non-embedding params): Qwen3-0.6B 440,467,456; 1.7B 1,409,410,048; 4B 3,633,511,936; 8B 6,946,075,648; 14B 13,212,482,560; 32B 31,206,298,624; Llama-3.2-1B 973,146,112; Llama-3.2-3B 2,818,747,392; Llama-3.1-8B 6,979,588,096.
- Qwen3-32B validation configs (Nos. 245-250): 8-bit G128 Cb128; 4-bit (G32,Cb128), (G128,Cb8), (G128,Cb128), (G1024,Cb128); 3-bit G128 Cb128. No 2-bit, and only one 3-bit point.
- Llama-3 configs are one-factor-at-a-time, not a full grid: G=128 with Cb in {8,32,128,1024}, and Cb=128 with G in {32,64,128,1024}, at 3 and 4 bits (App. D.1, p.14). No 2-bit and no 8-bit Llama runs.

## Empirical numbers

**Table 1 (p.7), general law ablation, Qwen3, "165 fitted configurations":**

| Formulation | A | alpha(N) | beta(log2 B) | gamma(log2 Cb) | delta(G) | Adj R2_L | Adj R2_O |
|---|---|---|---|---|---|---|---|
| f(N,B,Cb,G) | 3.98e3 | -0.359 | -1.067 | -0.032 | 0.073 | 0.9425 | 0.9475 |
| f(N,B) | 5.39e3 | -0.359 | -1.071 | - | - | 0.9038 | 0.9125 |
| f(N,B,G) | 3.77e3 | -0.359 | -1.071 | - | 0.073 | 0.9420 | 0.9466 |
| f(N,B,Cb) | 5.69e3 | -0.359 | -1.067 | -0.032 | - | 0.9041 | 0.9131 |

G accounts for nearly all the gain over f(N,B) (0.9125 -> 0.9466); Cb adds 0.0006-0.0009.

**Table 2 (p.7), task-stratified, Qwen3:**

| Level | A | alpha | beta | gamma | delta | Adj R2_L | Adj R2_O |
|---|---|---|---|---|---|---|---|
| General | 3.98e3 | -0.359 | -1.067 | -0.032 | 0.073 | 0.9425 | 0.9475 |
| L1 KM | 2.08e3 | -0.315 | -0.964 | -0.040 | 0.064 | 0.9341 | 0.9350 |
| L2 KA | 7.37e3 | -0.409 | -0.982 | -0.023 | 0.069 | 0.9550 | 0.9626 |
| L3 KR | 1.27e4 | -0.405 | -1.356 | -0.034 | 0.087 | 0.9156 | 0.9218 |

**Table 3 (p.8), Llama-3 (42 configs, 3/4-bit):**

| Level | A | alpha | beta | gamma | delta | Adj R2_O |
|---|---|---|---|---|---|---|
| General | 2.91e3 | -0.333 | -1.501 | -0.056 | 0.072 | 0.9595 |
| L1 KM | 5.32e2 | -0.249 | -1.596 | -0.060 | 0.074 | 0.9622 |
| L2 KA | 2.19e4 | -0.447 | -1.462 | -0.045 | 0.073 | 0.9709 |
| L3 KR | 9.66e3 | -0.373 | -1.645 | -0.071 | 0.080 | 0.9277 |

**Figure 5 caption (p.6), 3-bit-only general law:** $\mathrm{Acc}_{adj} = \exp(-966.56\, N^{-0.322} (\log_2 C_b)^{-0.103} G^{0.117})$, Adj R2_O = 0.97.

**Table 5 (p.13), per-level ablation (Adj R2_O):** KM 0.8993 (N,B) / 0.9326 (+G) / 0.9015 (+Cb) / 0.9350 (full). KA 0.9362 / 0.9624 / 0.9362 / 0.9626. KR 0.8775 / 0.9212 / 0.8779 / 0.9218.

**Table 6 (p.14), MAE of predicted accuracy:** Qwen3 fit: General 0.0267, KM 0.0219, KA 0.0254, KR 0.0361. Qwen3-32B validation: General 0.0630, KM 0.0946, KA 0.0292, KR 0.0555. Llama-3 fit: General 0.0171, KM 0.0147, KA 0.0172, KR 0.0227.

**Table 7 (p.15), Qwen3 exponent SE and 95% CI:**

| Level | alpha | beta | gamma | delta |
|---|---|---|---|---|
| General | -0.359 +- 0.008 [-0.374,-0.344] | -1.067 +- 0.062 [-1.189,-0.944] | -0.033 +- 0.021 [-0.073,+0.008] | +0.074 +- 0.007 [+0.060,+0.087] |
| KM | -0.315 +- 0.007 [-0.329,-0.301] | -0.964 +- 0.058 [-1.078,-0.849] | -0.040 +- 0.019 [-0.078,-0.002] | +0.065 +- 0.007 [+0.051,+0.078] |
| KA | -0.409 +- 0.007 [-0.424,-0.395] | -0.982 +- 0.061 [-1.102,-0.863] | -0.023 +- 0.020 [-0.063,+0.016] | +0.069 +- 0.007 [+0.055,+0.082] |
| KR | -0.405 +- 0.011 [-0.425,-0.384] | -1.356 +- 0.085 [-1.523,-1.189] | -0.034 +- 0.028 [-0.089,+0.022] | +0.087 +- 0.010 [+0.068,+0.107] |

**Table 8 (p.15), Llama-3 exponent SE and 95% CI:**

| Level | alpha | beta | gamma | delta |
|---|---|---|---|---|
| General | -0.333 +- 0.013 [-0.360,-0.307] | -1.501 +- 0.091 [-1.685,-1.318] | -0.056 +- 0.030 [-0.117,+0.005] | +0.072 +- 0.011 [+0.050,+0.093] |
| KM | -0.249 +- 0.011 [-0.273,-0.226] | -1.596 +- 0.079 [-1.756,-1.437] | -0.060 +- 0.026 [-0.113,-0.007] | +0.074 +- 0.009 [+0.055,+0.093] |
| KA | -0.447 +- 0.014 [-0.475,-0.419] | -1.462 +- 0.095 [-1.655,-1.268] | -0.045 +- 0.032 [-0.109,+0.019] | +0.073 +- 0.011 [+0.050,+0.096] |
| KR | -0.373 +- 0.019 [-0.411,-0.334] | -1.645 +- 0.131 [-1.911,-1.379] | -0.071 +- 0.044 [-0.159,+0.018] | +0.080 +- 0.016 [+0.048,+0.111] |

No raw per-configuration accuracies are tabulated anywhere in the PDF; only fitted coefficients, fit statistics and plots.

## Calibration setup and calibration-sensitivity evidence

- Calibration corpus: C4, samples randomly drawn, fixed sequence length 2048 (App. A.1, p.12). GPTQ via the GPTQModel library, default hyperparameters otherwise.
- Cb = number of calibration samples, swept over {8, 32, 128, 1024} (Sec. 4.1, p.6). Figure 3 (left) axis also shows 256 and 512 ticks at 3-bit, G=128 (p.4).
- No seed/sample-draw variance is reported; no alternative calibration dataset; only set size is varied, never content or domain.
- Evidence on Cb:
  - Fig. 3 left (p.4), 3-bit, G=128: accuracy rises with Cb and saturates (per prose, p.3).
  - Overall effect is small: gamma = -0.032 (Table 1), adding Cb moves Adj R2_O from 0.9125 to 0.9131, and the general-law gamma 95% CI includes zero in both families (Table 7: [-0.073,+0.008]; Table 8: [-0.117,+0.005]).
  - Only KM has a gamma CI excluding zero: Qwen3 [-0.078,-0.002], Llama-3 [-0.113,-0.007] (Tables 7, 8). The Qwen3 upper bound is -0.002, i.e. marginal.
  - Restricting to 3-bit: |gamma| rises from 0.032 to 0.103 (Sec. 4.2.2 and Fig. 5 caption, p.6).
  - 2-bit, N >= 4B: "calibration dependence intensifies (gamma ~ -0.58)" (Sec. 4.3.2, p.8); it is not stated which task level this value belongs to, and no CI is given.
- Authors' mechanistic story for KM calibration sensitivity (FFN key-value lookup, Geva et al. 2021b; p.7) is a hypothesis, not tested.

## 2-bit vs 3-bit vs 4-bit

- **4-bit and 8-bit**: near BF16; Fig. 2 caption (p.4) says BF16 and 8-bit curves overlap. 8-bit run only at G=128, Cb=128 "due to marginal variance" (p.6). No separate 4-bit-only fit is reported.
- **3-bit**: usable but markedly more sensitive to fine-grained factors. 3-bit-only general fit: alpha -0.322, gamma -0.103, delta 0.117, Adj R2_O 0.97 (Fig. 5 caption; Sec. 4.2.2, p.6), versus pooled gamma -0.032, delta 0.073. Six Qwen3-0.6B 3-bit G=1024 configurations fall to Acc_adj <= 0.01 and are filtered (App. A.4, p.12).
- **2-bit**: excluded from the main fits "to strictly preserve power-law assumptions" (p.6). Described as a "phase transition" (Sec. 4.3.2, pp.7-8):
  - N < 2B (Qwen3-0.6B, 1.7B): collapse on all tasks; scaling law does not converge, Adj R2_O < 0.
  - N >= 4B: KM and KA still fit (Adj R2_O ~ 0.91 and ~ 0.87, Fig. 6 caption, p.8) with delta(G) ~ 0.60 (KM) and ~ 0.33 (KA), gamma ~ -0.58; KR surface is flat, Adj R2_O ~ 0.22, i.e. reasoning collapses regardless of G and Cb.
  - Fig. 2 prose (p.3): 2-bit at Cb=128, G=128 stays near the 0.25 random baseline, improving only slightly at large N.
  - All 2-bit exponents are given with "~" in prose/caption only; no table, no SE.
- Bit-width exponent by level (Table 2): KR beta -1.356 vs KM -0.964 and KA -0.982 ("nearly 40%" larger, p.7). On Llama-3 the gap is much smaller: KR -1.645 vs KM -1.596, KA -1.462 (Table 3), and the beta CIs overlap heavily (Table 8).

## Cross-layer / cross-block error and error propagation

Nothing. The paper treats GPTQ as a black box and never measures per-layer or per-block error, accumulation across depth, or compensation between layers. The only uses of the idea are (a) the one-line description of GPTQ as minimising error "layer-by-layer" (p.2) and (b) an untested hypothesis that reasoning is fragile because noise "accumulates at each step ('error propagation')" of a long logical chain (p.7) - that is propagation over reasoning steps, not over network layers. Depth is not a variable; N is the only architecture descriptor.

## Compute cost

Not reported. No GPU hours, hardware, or quantization wall-clock. The only hints: 293 GPTQ runs x 14 benchmarks, and the Llama-3 grid was reduced to one-factor-at-a-time "while maintaining computational feasibility" (p.14).

## Hidden assumptions and implementation details

- Separable multiplicative form: no interaction terms, yet the paper's own 3-bit-only and 2-bit refits show gamma and delta change strongly with B (0.032 -> 0.103 -> ~0.58; 0.073 -> 0.117 -> ~0.33-0.60). The pooled law is therefore mis-specified in exactly the low-bit regime it advertises; the authors handle this by refitting per bit-width rather than adding a B x G or B x Cb term.
- $(\log_2 B)^\beta$ with B in {3,4,8} gives only three distinct values of the regressor (two for Llama-3), so beta is identified from very few levels; 8-bit contributes one configuration per model.
- $\log_2 C_b$ and $\log_2 B$ transforms are chosen to match observed saturation (Sec. 3.3.2, p.5); alternatives are not compared.
- Collapsed points (Acc_adj <= 0.01) are dropped, which censors the worst outcomes and biases the fit towards the non-collapsed regime (App. A.4).
- Random-baseline adjustment uses ~0 for generative tasks, 0.25/0.5/0.2 for MC tasks (Table 4, p.13).
- Evaluation: lm-eval v0.4.9, mostly 5-shot; MC tasks use acc_norm, generative use exact_match; TREx uses one Pararel template per relation (39 relations, object at sentence end) with P@5; SQuAD (LAMA) also P@5 and has only 212 items (Table 4, App. A.1).
- GPTQ only; AWQ and QuIP were not used because available implementations restrict bit-widths/architectures (p.6). Weight-only quantization, dense Transformers only (Limitations, p.9).
- G=1024 as "group size" is the coarsest setting; smaller G costs extra bits for scales/zero-points, but the laws use nominal B, not effective bits per weight. This overhead is never accounted for (my observation).
- Single calibration draw per configuration as far as the text shows; no repeated seeds, so run-to-run noise is folded into the regression residual.

## Findings buried in appendices

- App. A.4 (p.12): exactly 6 Qwen3 configurations are filtered, all 0.6B / 3-bit / G=1024.
- Table 7 (p.15): gamma is not significant for General, KA or KR on Qwen3; only KM's CI excludes zero, barely.
- Table 8 (p.15): same pattern on Llama-3 - gamma significant only for KM.
- Table 6 (p.14): extrapolation to Qwen3-32B is worst for KM (MAE 0.0946, over 4x the in-sample 0.0219); the prose highlights only KA (~2.9%) and KR (~5.5%).
- App. D.1 (p.14): the Llama-3 "validation" is a refit with new coefficients on a one-factor-at-a-time design, not a transfer of the Qwen3 coefficients.
- Table 9: Qwen3-32B validation has a single 3-bit point and no 2-bit points, so low-bit extrapolation in N is essentially untested.

## Internal inconsistencies I noticed

- App. A.4 says 6 filtered configurations all share 0.6B, 3-bit, G=1024, but Table 9 lists only 4 such configurations (Nos. 29-32, Cb in {8,32,128,1024}). Possibly the count is across task levels; the text does not say.
- Table 1 caption says "165 fitted configurations". 245 Fit rows minus 80 two-bit rows = 165, which would be before removing the 6 filtered ones; whether n=165 or n=159 is used is unclear.
- Table 9 labels all 2-bit Qwen3 rows as "Fit" although 2-bit is excluded from the main fit.
- Minor rounding differences: general gamma -0.032 (Tables 1, 2) vs -0.033 (Table 7); delta 0.073 vs 0.074; KM delta 0.064 vs 0.065.
- Sec. 4.4 (p.8) calls KR "calibration sensitive" on Llama-3 (gamma -0.071, the largest point estimate), but its CI [-0.159,+0.018] includes zero (Table 8).
- Sec. 4.4 says KA has "the lowest sensitivity to quantization coefficients" on Llama-3; true for beta and gamma, but delta is 0.073 for KA vs 0.074 KM, 0.072 General - indistinguishable.
- On Qwen3 the headline "KA is scale-responsive" rests on alpha -0.409 (KA) vs -0.405 (KR): CIs overlap (Table 7), so KA and KR are not distinguishable in scale sensitivity; the contrast is really KM vs the other two.

## Contradictions with other work that the paper states

None stated explicitly. The paper positions itself as extending, not contradicting, Ouyang et al. (2024), Kumar et al. (2025), Xu et al. (2024), saying they treat G and Cb as constants and consider only aggregate performance (pp.1-2). It cites Li et al. (2024) for the sub-4-bit performance cliff and Williams & Aletras (2024) for non-linear calibration utility as consistent with its findings (p.5).

## Limitations and open questions

- Stated (p.9): weight-only quantization, dense Transformers only; activation quantization and MoE left for future work.
- Not stated, but evident:
  - GPTQ only; whether exponents transfer to other PTQ methods is unknown.
  - Only calibration set size is varied - not calibration source, sequence length, or sampling seed. For a calibration-sensitivity chapter, this paper supports "size matters little at 4 bits, more at 3 bits, a lot at 2 bits, and most for factual recall", with weak statistical backing (gamma significant only for KM).
  - No effective-bits accounting for small G.
  - 2-bit results are approximate values in prose with no table or uncertainty.
  - No mechanism evidence (no layer-wise analysis) behind the KM/KA/KR explanations.
  - Task taxonomy is by benchmark assignment (Table 4); e.g. ARC-Easy is KA while ARC-Challenge and OpenbookQA are KR. Sensitivity to this assignment is not tested.
  - Largest fitted model is 14B; one family (Qwen3) carries the main fit.
