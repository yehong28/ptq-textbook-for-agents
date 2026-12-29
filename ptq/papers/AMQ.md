# AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models

- **Title on page 1:** "AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models" (matches filename AMQ.pdf).
- **Authors:** Sangjun Lee*, Seung-taek Woo*, Jungyu Jin, Changhun Lee, Eunhyeok Park (* equal contribution).
- **Affiliations:** Graduate School of Artificial Intelligence and Department of Convergence IT Engineering, POSTECH.
- **arXiv:** 2509.12019v1 [cs.LG], 15 Sep 2025 (p.1 margin stamp). No venue is printed in the PDF. Code: https://github.com/dlwns147/amq (p.1).
- **Source read:** `ptq/inbox/text/AMQ.txt` (page-marked text extraction of the PDF), 19 PDF pages.

## Read coverage

- Pages 1-19 of 19 read in full: main text (pp.1-9), references (pp.10-12), Appendices A-H (pp.13-19).
- Not readable: all figures (Figs. 1-14) are plots/heatmaps; only captions and axis labels survive text extraction. Any statement below about a figure is the paper's prose claim, not something I read off the plot.
- Tables were extracted as one cell per line. Tables 1, 3, 12-19 are reconstructible row by row; Table 5 has merged cells and its dataset-to-row mapping is partly ambiguous (flagged below). Table 2 and Tables 14/16/18 place the BitStack row before the memory/bits cell; I paired them by the obvious order.

## Core problem

Given a fixed memory budget, choose a per-linear-layer bit-width (2, 3 or 4 bits, group size 128) for weight-only quantization so that model quality is maximal. The space is 3^224 ≈ 10^106 for Llama 2 7B (224 linear layers) (Sec. 3.1, p.3; abstract says "over 10^100"). Black-box search is infeasible naively because (a) producing a quantized model per configuration with an activation-dependent method is expensive (AWQ: about 1.5 h on one A100 for a 70B model at 4-bit, Sec. 3.3, p.3) and must be redone end to end per configuration, and (b) evaluating each candidate is expensive.

AMQ is not a new quantizer. It is a bit-allocation search wrapped around existing quantizers: search with HQQ as a proxy, deploy with AWQ (asymmetric clipping).

## Mathematics

### Search space (Sec. 3.1, p.3)

Configuration $x \in \{2,3,4\}^{L}$, one bit-width per linear layer, $L=224$ for Llama 2 7B, so $|\mathcal X| = 3^{224} \approx 10^{106}$. With group size 128 the average-bit range is stated as $[2.25, 4.25]$, i.e. the paper counts 0.25 bit/weight of per-group quantization-parameter overhead. The paper gives no explicit formula for average bits; the natural reading is a parameter-count-weighted mean, $\bar b(x) = \sum_l n_l (x_l + 0.25) / \sum_l n_l$ [my reading, not printed].

### Pruning rule (Sec. 3.2, p.3; App. C, p.13)

Sensitivity $s_l$ = quality loss when layer $l$ alone is set to 2-bit and all others stay at 4-bit. Fig. 2 shows this as WikiText-2 PPL with HQQ; App. C says the pruning step actually uses the JSD score on the calibration set. Rule:

$$ s_l > 2 \cdot \operatorname{median}_k(s_k) \;\Rightarrow\; x_l \equiv 4 \text{ (fixed, removed from search)} $$

Excluded: 4, 3, 5 layers for Llama 2 7B, 13B, 70B = 1.8%, 1.1%, 0.9% of linear layers (p.3).

### Proxy theorem (Sec. 3.3, p.4; proof App. A, p.13)

Let $S:\mathcal X\to\mathbb R_{>0}$ be size, $Q_1$ (proxy) and $Q_2$ (activation-dependent) injective quality scores. If

$$ Q_1(x) < Q_1(y) \Rightarrow Q_2(x) < Q_2(y) \quad \forall x,y\in\mathcal X, $$

then the Pareto frontier of $(Q_1,S)$ equals that of $(Q_2,S)$.

Proof steps as printed: injectivity makes both strict total orders, so the implication upgrades to an equivalence $Q_1(x)<Q_1(y) \iff Q_2(x)<Q_2(y)$ (contrapositive plus no ties). Take $a\in F_1\setminus F_2$: some $b$ has $Q_2(b)>Q_2(a)$ and $S(b)\le S(a)$; order equivalence gives $Q_1(b)>Q_1(a)$, so $b$ dominates $a$ under $(Q_1,S)$, contradiction. Symmetric argument gives $F_2\subseteq F_1$.

Comment: this is a statement that exact rank preservation implies frontier preservation, which is close to tautological. The entire empirical burden sits on whether HQQ rank-preserves AWQ/GPTQ, and that evidence is Fig. 6 only (Llama 2 7B, a randomly sampled 20% of the AMQ-found Pareto frontiers, WikiText-2 PPL of HQQ vs AWQ vs GPTQ). No rank-correlation number (Kendall/Spearman) is reported anywhere. Note also that the sample is drawn from frontier points, not from the whole space, so it does not test whether off-frontier points are mis-ranked.

### Quality score (Sec. 3.4, p.4)

Jensen-Shannon divergence between the output logit distributions of the quantized and FP models on the calibration set. The formula is not printed. [FROM MEMORY] standard form: $\mathrm{JSD}(p\|q)=\tfrac12 \mathrm{KL}(p\|m)+\tfrac12\mathrm{KL}(q\|m)$, $m=\tfrac12(p+q)$.

### Predictor (Sec. 3.4, p.5)

RBF surrogate $\hat Q(x)$ fitted on archive pairs (configuration, JSD). Kernel, features, and encoding of $x$ are not specified in the paper.

### Search objective (Sec. 3.5, p.5)

Bi-objective minimisation with NSGA-II: $\min_x \big(\hat Q(x),\ \bar b(x)\big)$, with true JSD evaluations of the proposed candidates fed back into the archive each iteration.

## Algorithm (Algorithm 1, App. B, p.13)

```
Input: search space S, precomputed HQQ proxy layers Q2,Q3,Q4, calibration set D,
       N initial samples, I iterations, target bits B
S <- SpaceShrink(S, D)              # fix layers with sensitivity > 2x median to 4-bit
A <- {}                             # archive
for i in 1..N:
    a <- RandomSample(S)
    Qa <- Assemble(a, Q2, Q3, Q4)   # pick precomputed 2/3/4-bit HQQ layer per position
    A <- A + (a, Evaluate(Qa, D))   # JSD vs FP model
for j in 1..I:
    P <- Re/TrainPredictor(A)       # RBF
    front <- ParetoSort(A)
    C <- NSGA-II(front, P)          # objectives: predicted score, average bits
    for a in C:
        A <- A + (a, Evaluate(Assemble(a,...), D))
a* <- SelectOptimal(A, B)           # lowest score within +-0.005 bits of target (App. C)
return a*
then (outside Algorithm 1): quantize with AWQ + asymmetric clipping using a*
```

Hyper-parameters (Table 6, p.13), Llama 2 7B / 13B / 70B: search iterations 200 / 200 / 250; NSGA-II candidates per iteration 50; initial ("Pretraining Data") samples 250 / 300 / 600; NSGA-II population 200; NSGA-II iterations 20; crossover 0.9; mutation 0.1; subset pop 100.

Consistency check (mine): 250 + 200 x 50 = 10,250 true evaluations for 7B, which matches "evaluates only 10,250 candidates directly"; 200 x 200 x 20 = 800,000 predictor calls, matching "over 800,000 samples" (Sec. 5.1, p.8).

## Calibration setup

- 128 samples from the WikiText-2 train set, used both for the per-layer sensitivity measurement and for scoring candidates during search (Sec. 4, p.5; App. C, p.13). Sequence length is not stated.
- Final quantizer: AWQ "following its original settings except for asymmetric clipping" (Gong et al. 2024 / LLMC), group size 128 (Sec. 4, p.5). AWQ's own calibration data is therefore whatever AWQ's defaults are; the paper does not restate it.
- Table 5 footnote (p.9): for the C4 variant they use 32 C4 samples "to approximate the token count of 128 samples from WikiText-2". This implies the WikiText-2 samples are about a quarter of the C4 sample length, but the lengths are not given.

### Calibration-sensitivity evidence (Table 5, p.9; Sec. 5.2, p.8)

Only the pruning step is ablated against calibration set (WikiText-2 vs C4) and threshold (1.5x, 2x, 3x, 5x median). Reported metric is C4 PPL at 2.5 / 3 / 3.5 / 4 bits. Extraction caveat: merged cells; where a dataset row has no numbers it apparently shares the row above or below.

Mistral 7B v0.3:
| Threshold | Outlier layers | # (share) | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|---|---|
| 1.5x | V:[3], Down:[1,31] | 3 (1.34%) | 12.61 | 10.05 | 9.04 | 8.73 |
| 2x | Down:[1] | 1 (0.45%) | 12.67 | 10.08 | 9.03 | 8.74 |
| 2x (C4 row) | Down:[1,31] | 2 (0.89%) | 12.87 | 9.97 | 9.03 | 8.73 |
| 3x | Down:[1] | 1 (0.45%) | 12.67 | 10.08 | 9.03 | 8.74 |
| 5x | (no numbers extracted) | | | | | |

Llama 2 13B:
| Threshold | Outlier layers | # (share) | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|---|---|
| 1.5x | V:[0,1,2], Down:[0,3,39] | 6 (2.14%) | 9.43 | 7.78 | 7.13 | 6.91 |
| 2x | V:[0], Down:[0,3] | 3 (1.07%) | 9.39 | 7.77 | 7.13 | 6.91 |
| 2x (C4 row) | V:[0,1], Down:[0,3] | 4 (1.43%) | 9.38 | 7.75 | 7.13 | 6.91 |
| 3x | V:[0], Down:[0,3] | 3 (1.07%) | 9.39 | 7.77 | 7.13 | 6.91 |
| 5x | Down:[0,3] | 2 (0.71%) | 9.45 | 7.78 | 7.15 | 6.91 |
| 5x (C4 row) | V:[0], Down:[0,3] | 3 (1.07%) | 9.46 | 7.80 | 7.13 | 6.91 |

Reading: sensitive layers are early V projections and early/late MLP Down projections regardless of calibration set; excluded share 0.45-2.14%; C4 PPL moves by at most about 0.2 at 2.5 bits and essentially not at all at 3.5-4 bits. Largest spread is at the lowest bit-width (Mistral 2.5-bit: 12.61 to 12.87).

What is NOT tested: the calibration set used for the JSD search objective itself, number of calibration samples, sequence length, or seeds of the calibration draw. The search always scores on WikiText-2 train and reports WikiText-2 test PPL, so WikiText-2 numbers carry an in-distribution advantage; C4 and zero-shot are the cleaner signals.

Seed robustness (Fig. 11, Sec. 5.3, p.8): six random seeds on Llama 2 7B, C4 PPL of the frontier at iterations 10/20/50/200; the paper says variation shrinks with iterations. No numeric variance is printed.

## Empirical numbers

### Table 1 (p.6): any-size compression, Llama 2, Wiki2 PPL / C4 PPL / zero-shot avg (6 tasks)

| Model | Bits (Mem MB) | PB-LLM | BitStack | AMQ |
|---|---|---|---|---|
| 7B (FP16 5.47 / 7.26 / 70.49) | 2.5 (2,431) | 24.53 / 32.05 / 44.40 | 8.92 / 12.09 / 59.91 | 9.24 / 12.37 / 60.56 |
| | 3.0 (2,817) | 11.60 / 14.81 / 56.53 | 7.46 / 10.13 / 63.63 | 6.83 / 9.03 / 65.59 |
| | 3.5 (3,203) | 7.90 / 10.40 / 64.12 | 6.72 / 9.04 / 65.54 | 5.95 / 7.90 / 68.41 |
| 13B (FP16 4.88 / 6.73 / 73.23) | 2.5 (4,408) | 32.70 / 42.50 / 46.55 | 7.46 / 10.13 / 65.21 | 6.88 / 9.46 / 67.05 |
| | 3.0 (5,164) | 9.57 / 13.30 / 63.48 | 6.33 / 8.73 / 69.25 | 5.68 / 7.80 / 70.31 |
| | 3.5 (5,920) | 6.79 / 9.44 / 68.68 | 5.76 / 7.93 / 70.87 | 5.20 / 7.13 / 72.34 |
| 70B (FP16 3.32 / 5.71 / 77.75) | 2.5 (21,403) | n/a | 4.91 / 7.43 / 72.92 | 4.90 / 7.25 / 73.75 |
| | 3.0 (25,483) | n/a | 4.34 / 6.69 / 75.44 | 4.01 / 6.29 / 76.05 |
| | 3.5 (29,563) | n/a | 3.95 / 6.30 / 76.50 | 3.62 / 5.93 / 77.11 |

Note the 7B 2.5-bit row: BitStack has lower PPL on both Wiki2 and C4 (8.92/12.09 vs 9.24/12.37) while AMQ has higher zero-shot average. The text (Sec. 4.1, p.5) says AMQ "consistently outperforms BitStack"; that is true for average accuracy but not for PPL at this point. 70B at 3.5 bits: 77.11 / 77.75 = 99.18% of FP16 (p.5).

### Table 3 (p.7) / Table 13 (p.17): AMQ vs fixed precision, Llama 2, Wiki PPL / C4 PPL / zero-shot avg

| Model | Setting | GPTQ | AWQ | AMQ |
|---|---|---|---|---|
| 7B | 2.25 (w2g128) vs AMQ 2.35 | 61.77 / 44.10 / 43.19 | 2.22e5 / 1.68e5 / 36.12 | 11.49 / 15.12 / 57.86 |
| | 3.0 (w3) | 9.27 / 11.81 / 60.70 | 15.45 / 17.44 / 54.67 | 6.83 / 9.03 / 65.59 |
| | 3.25 (w3g128) | 6.45 / 8.53 / 67.22 | 6.25 / 8.30 / 67.63 | 6.20 / 8.25 / 67.94 |
| | 4.0 (w4) | 6.09 / 7.86 / 68.55 | 5.83 / 7.72 / 69.10 | 5.68 / 7.54 / 69.29 |
| 13B | 2.25 vs 2.35 | 27.78 / 23.39 / 45.64 | 1.22e5 / 9.55e4 / 40.59 | 7.60 / 10.29 / 64.59 |
| | 3.0 | 6.75 / 8.96 / 67.39 | 6.45 / 9.07 / 67.34 | 5.68 / 7.80 / 70.31 |
| | 3.25 | 5.48 / 7.49 / 70.89 | 5.32 / 7.31 / 72.11 | 5.36 / 7.33 / 71.52 |
| | 4.0 | 5.19 / 7.06 / 71.85 | 5.06 / 6.96 / 72.59 | 5.03 / 6.91 / 72.98 |
| 70B | 2.25 vs 2.35 | 8.33 / 10.71 / 59.85 (Table 13: 60.40) | 7.25e4 / 6.56e4 / 40.54 | 5.17 / 7.59 / 73.45 |
| | 3.0 | 4.88 / 7.11 / 73.31 | 4.36 / 6.63 / 75.10 | 4.01 / 6.29 / 76.05 |
| | 3.25 | 3.88 / 6.11 / 76.64 | 3.74 / 6.04 / 76.58 | 3.73 / 6.03 / 76.38 |
| | 4.0 | 3.59 / 5.90 / 77.07 | 3.48 / 5.84 / 77.41 | 3.46 / 5.80 / 77.48 |

- 13B at 3 bits: 70.31 / 73.23 = 96.01% of FP16 (p.7).
- Internal inconsistency: Llama 2 70B GPTQ w2g128 average is 59.85 in Table 3 but 60.40 in Table 13; the six per-task numbers in Table 13 average to 60.40.
- Caption caveat (Table 3): at 2.25 bits AMQ has no freedom (all layers 2-bit) and "matches asymmetric clipping in AWQ", so AMQ is reported at 2.35 bits instead, i.e. the 2-bit comparison is not iso-memory (2,315 vs 2,238 MB on 7B).
- "3.0" and "4.0" baselines are per-channel w3/w4 without groups; AMQ at 3.0/4.0 average bits uses g128 with the 0.25-bit overhead counted, so AMQ at "4.0" is a mix of g128 layers below 4-bit and 4-bit ones. The caption says GPTQ/AWQ parameter overhead at w3/w4 is omitted as negligible.

### Table 2 (p.7): 5-shot MMLU / GSM8K

| Model | Bits | BitStack | AMQ |
|---|---|---|---|
| Mistral 7B v0.3 (FP16 62.40 / 36.32) | 2.5 | 34.60 / 3.18 | 45.41 / 3.49 |
| | 3 | 44.87 / 10.70 | 53.57 / 16.00 |
| | 3.5 | 52.70 / 17.29 | 59.12 / 27.22 |
| | 4 | 54.20 / 22.44 | 61.12 / 29.64 |
| Llama 3.1 8B (FP16 65.20 / 50.57) | 2.5 | 30.63 / 1.59 | 32.10 / 2.35 |
| | 3 | 44.03 / 4.55 | 52.78 / 19.86 |
| | 3.5 | 52.35 / 11.68 | 60.68 / 31.92 |
| | 4 | 57.18 / 20.85 | 62.68 / 40.41 |
| Qwen2.5 14B (FP16 79.85 / 87.72) | 2.5 | 60.24 / 34.95 | 63.65 / 36.69 |
| | 3 | 67.66 / 65.73 | 71.61 / 73.39 |
| | 3.5 | 72.55 / 72.02 | 76.93 / 80.52 |
| | 4 | 74.43 / 79.30 | 78.69 / 83.24 |

GSM8K collapses far faster than MMLU or the zero-shot average: Llama 3.1 8B at 2.5 bits is 2.35 vs 50.57 FP16; at 4 bits still 40.41 vs 50.57.

### Other models (App. H)

- Table 14 (p.17), Llama 3.1, Wiki2 / C4 / avg. 8B FP16 6.24 / 9.54 / 74.96; AMQ 2.5: 17.76 / 26.32 / 60.30 (BitStack 23.28 / 38.23 / 58.19); 3.0: 9.44 / 14.68 / 69.39 (12.55 / 20.47 / 64.40); 3.5: 7.39 / 11.56 / 71.58 (9.47 / 15.29 / 68.59); 4.0: 6.83 / 10.60 / 73.98 (8.39 / 13.47 / 70.95). 70B FP16 2.81 / 7.11 / 80.96; AMQ 2.5: 7.62 / 12.14 / 74.33 (BitStack 7.55 / 12.92 / 74.51, i.e. BitStack wins Wiki2 and avg here); 3.0: 5.84 / 9.74 / 77.81 (6.38 / 11.21 / 76.30); 3.5: 4.26 / 8.20 / 79.11 (5.44 / 9.52 / 78.24); 4.0: 3.49 / 7.61 / 80.14 (4.98 / 8.92 / 79.17).
- Table 15 (p.18), Llama 3.1 fixed precision. 8B: GPTQ w2g128 3247.77 / 734.82 / 37.46; AWQ w2g128 1.5e6 / 1.9e6 / 35.59; AMQ 2.35 50.00 / 61.40 / 48.37. w3: GPTQ 13.37 / 18.36 / 58.21, AWQ 18.13 / 31.70 / 63.11, AMQ 9.44 / 14.68 / 69.39. w3g128: GPTQ 26.95 / 21.35 / 61.10, AWQ 8.14 / 12.79 / 70.56, AMQ 7.96 / 12.45 / 70.98. w4: GPTQ 87.50 / 53.10 / 54.47, AWQ 7.18 / 11.07 / 73.38, AMQ 6.83 / 10.60 / 73.98. 70B: GPTQ w2g128 113.22 / 131.90 / 40.02; AWQ w2g128 1.8e6 / 1.5e6 / 40.65; AMQ 2.35 8.46 / 13.18 / 71.01; GPTQ w3 1.6e4 / 1.3e4 / 36.17; AWQ w3 43.14 / 43.59 / 47.68; AMQ 3.0 5.84 / 9.74 / 77.81; w3g128 GPTQ 5.17 / 8.76 / 71.09, AWQ 4.80 / 8.62 / 79.15, AMQ 5.09 / 8.91 / 78.83; GPTQ w4 1.4e4 / 8.8e3 / 36.73; AWQ w4 4.18 / 8.29 / 75.95 (WinoGrande 63.06); AMQ 4.0 3.49 / 7.61 / 80.14.
  - The GPTQ baselines on Llama 3.1 are broken in places (8B w4 worse than w3; 70B w3 and w4 at 1e4 PPL while w3g128 is 5.17). The paper does not comment. Treat Llama 3.1 GPTQ rows as unreliable baselines, not as evidence about GPTQ.
- Table 16 (p.18), Qwen2.5 any-size. 7B FP16 6.85 / 11.89 / 74.26; AMQ 2.5: 12.85 / 19.81 / 64.28 (BitStack 20.97 / 38.16 / 61.33); 3.0: 8.74 / 14.30 / 70.27 (11.92 / 20.31 / 68.16); 3.5: 7.57 / 12.78 / 71.90 (9.17 / 15.86 / 72.62, BitStack higher avg); 4.0: 7.20 / 12.33 / 73.79 (8.36 / 14.43 / 73.65). 14B FP16 5.29 / 10.35 / 77.48; AMQ 2.5: 10.18 / 16.38 / 67.34 (13.14 / 22.54 / 65.05); 3.0: 7.23 / 12.31 / 74.66 (9.12 / 15.71 / 69.11); 3.5: 6.27 / 11.15 / 76.21 (7.29 / 13.22 / 74.42); 4.0: 5.81 / 10.73 / 77.34 (6.72 / 12.30 / 76.01).
- Table 17 (p.19), Qwen2.5 fixed precision. 7B: GPTQ w2g128 57.77 / 55.94 / 43.11; AWQ w2g128 1.1e7 / 1.3e7 / 36.27; AMQ 2.35 15.08 / 23.57 / 61.80; w3g128 GPTQ 8.19 / 13.28 / 68.67, AWQ 8.03 / 13.47 / 72.53, AMQ 7.91 / 13.21 / 71.31; w4 GPTQ 7.65 / 12.74 / 72.14, AWQ 7.63 / 13.13 / 73.06, AMQ 7.20 / 12.33 / 73.79. 14B: GPTQ w2g128 39.38 / 46.25 / 43.88; AWQ w2g128 3.7e7 / 3.4e7 / 40.31; AMQ 2.35 12.45 / 19.90 / 62.70; w3 GPTQ 9.81 / 14.68 / 63.64, AWQ 8.53 / 14.04 / 68.76, AMQ 7.23 / 12.31 / 74.66; w3g128 GPTQ 6.96 / 11.65 / 76.31, AWQ 6.65 / 11.60 / 75.83, AMQ 6.61 / 11.49 / 75.30; w4 GPTQ 6.31 / 11.10 / 76.86, AWQ 6.06 / 11.02 / 77.26, AMQ 5.81 / 10.73 / 77.34.
  - Suspected copy-paste error: the Qwen2.5 7B GPTQw3 and AWQw3 rows in Table 17 (13.37 / 18.36 / ... / 58.21 and 18.13 / 31.70 / ... / 63.11) are digit-for-digit identical to the Llama 3.1 8B GPTQw3 and AWQw3 rows of Table 15, across all nine columns. Do not cite the Qwen2.5 7B w3 baselines. Also Table 17 lists Qwen2.5 7B FP16 memory as 15,317 MB (the Llama 3.1 8B figure) while Table 16 says 14,525 MB.
- Table 18 (p.19), Mistral 7B v0.3 any-size. FP16 5.32 / 8.48 / 74.92; AMQ 2.5: 8.34 / 12.62 / 66.47 (BitStack 10.68 / 16.32 / 62.97); 3: 6.46 / 10.06 / 71.09 (7.94 / 12.20 / 67.63); 3.5: 5.69 / 9.01 / 73.18 (6.69 / 10.39 / 69.78); 4: 5.49 / 8.74 / 74.22 (6.24 / 9.70 / 71.37).
- Table 19 (p.19), Mistral fixed precision. GPTQ w2g128 23.71 / 27.85 / 46.26; AWQ w2g128 3.7e4 / 3.7e4 / 36.57; AMQ 2.35 10.34 / 15.47 / 63.72; w3 GPTQ 9.55 / 13.57 / 64.97, AWQ 7.54 / 12.14 / 67.48, AMQ 6.46 / 10.06 / 71.09; w3g128 GPTQ 6.20 / 9.63 / 71.18, AWQ 5.92 / 9.34 / 72.05, AMQ 5.91 / 9.33 / 72.66; w4 GPTQ 5.74 / 9.01 / 72.50, AWQ 5.72 / 9.02 / 73.22, AMQ 5.49 / 8.74 / 74.22.

### Heuristic search baselines (App. G, Tables 11-12, pp.15-16)

One-shot (rank by JSD sensitivity, top layers 4-bit, bottom 2-bit) and greedy (repeatedly drop to 2-bit the layer with least JSD damage). Llama 2 7B Wiki2 / C4 / avg:

| Bits | One-shot | Greedy | AMQ |
|---|---|---|---|
| 2.5 | 10.22 / 13.46 / 58.96 | 9.98 / 13.16 / 59.78 | 9.24 / 12.37 / 60.56 |
| 3.0 | 8.04 / 10.75 / 61.35 | 7.72 / 10.33 / 62.57 | 6.83 / 9.03 / 65.59 |
| 3.5 | 6.77 / 8.96 / 65.16 | 6.75 / 8.92 / 65.43 | 5.95 / 7.90 / 68.41 |

Llama 2 13B: 2.5: 7.74 / 10.54 / 64.79, 7.17 / 9.71 / 66.61, 6.88 / 9.46 / 67.05; 3.0: 6.56 / 8.89 / 67.72, 6.32 / 8.66 / 68.66, 5.68 / 7.80 / 70.31; 3.5: 5.80 / 7.80 / 69.75, 5.74 / 7.81 / 70.29, 5.20 / 7.13 / 72.34.

Both heuristics only use 2-bit and 4-bit (no 3-bit), which handicaps them at 3.0 and 3.5 average bits; the gap to AMQ is largest exactly there. Cost (Table 11, single RTX6000-ADA): one-shot 0.1 / 0.3 h, greedy 10 / 43 h, AMQ 7 / 16 h for 7B / 13B.

### Other ablations

- Predictor MLP vs RBF, Llama 2 7B (Table 9, p.14): differences at most 0.13 C4 PPL (2.5 bits: 12.24 MLP vs 12.37 RBF); otherwise within 0.04.
- Crossover 0.5/0.7/0.9 (Table 7, p.13) and mutation 0.01-0.3 (Table 8, p.14; its header is mislabelled "Crossover Prob."): Wiki2 within about 0.1, C4 within about 0.15 at every bit-width.
- Iterations (Table 10, p.14), C4 PPL at 2.5/3/3.5/4 bits: 7B 100 it (2 h) 12.34 / 9.10 / 7.90 / 7.55; 200 it (5 h) 12.37 / 9.03 / 7.90 / 7.54; 300 it (11 h) 12.32 / 9.06 / 7.89 / 7.53; 400 it (21 h) 12.32 / 9.06 / 7.90 / 7.53. 13B 100 it (3 h) 9.43 / 7.83 / 7.16 / 6.92; 200 (8 h) 9.39 / 7.77 / 7.13 / 6.91; 300 (16 h) 9.39 / 7.79 / 7.14 / 6.90; 400 (29 h) 9.39 / 7.76 / 7.13 / 6.90. The search is effectively converged by 100 iterations; search-to-search noise (about 0.05 PPL) is the same size as several of the "wins" over AWQ at 3.25 and 4.0 bits.
- Pruning on 70B (Figs. 9-10, Sec. 5.2, p.8): without pruning the search never visits configurations near 4.25 bits on Llama 2 70B. Figure-only, no numbers.

## How results differ at 2, 3 and 4 bits

- **Near 2 bits (2.25-2.5):** uniform AWQ w2g128 diverges on every model (PPL 3.7e4 to 3.7e7); GPTQ w2g128 is 8.33 (Llama 2 70B) to 3247.77 (Llama 3.1 8B). AMQ at 2.35 bits is 11.49 / 7.60 / 5.17 Wiki2 PPL on Llama 2 7B / 13B / 70B. So roughly 0.1 extra bit per weight, spent on the right layers, is the difference between collapse and a usable model. This is the paper's strongest result, but it is not iso-memory and the mechanism is simply "do not put the sensitive V/Down layers at 2-bit".
- **3 bits:** AMQ at 3.0 average bits (g128, mixed 2/3/4) clearly beats per-channel w3 GPTQ/AWQ (7B: 6.83 vs 9.27 / 15.45). But against w3g128 at 3.25 bits the advantage vanishes: 7B 6.20 vs 6.25 (AWQ), 13B 5.36 vs 5.32 (AWQ wins), 70B 3.73 vs 3.74 with AWQ and GPTQ both ahead on zero-shot average (76.58 / 76.64 vs 76.38); Qwen2.5 7B and 14B and Llama 3.1 70B also have AWQ w3g128 ahead on average accuracy. A large part of the "3.0-bit" win is grouping vs no grouping, not bit allocation.
- **4 bits:** gains are marginal (Llama 2 7B 5.68 vs 5.83 AWQ; 13B 5.03 vs 5.06; 70B 3.46 vs 3.48), within the search noise seen in Table 10. Exception: Llama 3.1 70B where AWQ w4 is 4.18 / avg 75.95 and AMQ 3.49 / 80.14, but that AWQ row has an odd WinoGrande of 63.06.
- **Model-size trend:** degradation at low bits shrinks with model size (Llama 2 at 2.5 bits: 60.56 / 70.49 for 7B, 67.05 / 73.23 for 13B, 73.75 / 77.75 for 70B).
- **Model-family trend:** Llama 3.1 8B is far more fragile than Llama 2 7B at the same bits (2.35 bits: 50.00 vs 11.49 Wiki2 PPL; 2.5 bits: 17.76 vs 9.24).
- **Task trend:** GSM8K degrades much faster than zero-shot multiple choice (Table 2).

## Cross-layer / cross-block error interaction and propagation

- The paper names the dependency explicitly: activation-dependent quantizers (AWQ, GPTQ) quantize each layer using activations produced by already-quantized preceding layers, so every bit configuration needs its own end-to-end conversion (Sec. 3.3, p.3; Fig. 3). AMQ's response is to ignore that dependency during search by using an activation-independent proxy (HQQ) whose per-layer results are precomputed once per bit-width and are composable.
- Hidden assumption: the ranking of configurations under independent per-layer HQQ equals the ranking under sequential, error-compensating AWQ/GPTQ. Support is Fig. 6 only (Llama 2 7B, frontier samples). There is no analysis of how upstream quantization error changes downstream layer sensitivity, no per-block error curve, and no measurement of error accumulation with depth.
- Sensitivity is measured one layer at a time (single layer to 2-bit, rest at 4-bit), i.e. first-order, no pairwise interaction. The interaction is left for the NSGA-II + predictor loop to learn implicitly. The failure of one-shot and greedy allocation (Table 12), which use the same JSD sensitivities, is indirect evidence that layer sensitivities are not additive, though the missing 3-bit option confounds that reading.
- Evidence on which layers matter (Fig. 2, Table 5, Fig. 12, Sec. 5.4, p.9): outliers are early V projections (layers 0-3) and early/late MLP Down projections (e.g. 0, 1, 3, 31, 39). As the budget falls, Q and K go to low bits first, then Gate; V keeps high bits. Early-layer sensitivity is consistent with error entering early and propagating through the residual stream, but the paper does not make or test that claim.
- Objective is end-to-end output JSD, not layer-wise reconstruction error, so the selection is implicitly propagation-aware even though the proxy quantizer is not.

## Compute cost

Table 4 (p.8), A100-80GB, #GPU / hours:

| Method | 7B search | 7B compress | 13B search | 13B compress | 70B search | 70B compress |
|---|---|---|---|---|---|---|
| AWQ | - | 1 / 0.15 | - | 1 / 0.28 | - | 1 / 1.5 |
| OmniQuant | - | 1 / 1.24 | - | 1 / 2.2 | - | 1 / 10 |
| BitStack | 1 / 10 | 1 / 2.25 | 1 / >72 | 1 / 4.25 | 2 / >300 | 1 / 23 |
| AMQ | 1 / 5 | 1 / 0.15 | 1 / 8 | 1 / 0.28 | 2 / 44 | 1 / 1.5 |

- AMQ's compression cost equals AWQ's because the final step is AWQ. The search cost is one-off per model and yields the whole frontier; a single-target comparison would be 5 h + 0.15 h vs 0.15 h.
- Table 11 reports AMQ at 7 / 16 h for 7B / 13B, but on an RTX6000-ADA, so it does not contradict Table 4 (5 / 8 h on A100).
- Time for precomputing the three HQQ proxy models is not separately reported.
- Throughput (Sec. 4.2, p.6; Figs. 5, 8): up to 2.67x over FP16 on L40S for Llama 2 7B and 3.16x for 13B; BitStack is slowed by weight reconstruction. Tokens/s are figure-only. Measured as median tokens/s generating 128 tokens at batch size 1. Kernels: TensorRT-LLM-based for 4-bit layers, AutoGPTQ kernels for 2/3-bit layers, FasterTransformer for attention and layer norm (App. C, p.13).

## Hidden assumptions and implementation tricks

- Selection tolerance: the reported model for a target is the lowest-score archive member within +-0.005 average bits (App. C).
- Search objective is JSD on 128 WikiText-2 train samples; evaluation includes WikiText-2 test. Model selection and headline PPL share a distribution.
- AWQ baseline rows use standard AWQ; AMQ's final quantizer is AWQ with asymmetric clipping (LLMC variant). The paper says AMQ at 2.25 bits "matches asymmetric clipping in AWQ", which implies the AWQ w2g128 rows (PPL 1e4-1e7) are a different, weaker AWQ variant than the one inside AMQ. So part of the AMQ-vs-AWQ gap at low bits may come from asymmetric clipping, not from bit allocation. No ablation separates the two.
- PB-LLM memory counts only weight memory, excluding index overhead (App. C), which favours PB-LLM; it still loses.
- BitStack uses the authors' released weights.
- Only {2,3,4} bits; no 1-bit, no 5+ bits, so the frontier cannot exceed 4.25 bits and cannot give sensitive layers more than 4 bits.
- Group size fixed at 128; group size is not searched.
- Theorem requires injective scores (no ties) and exact rank preservation; neither is verified.
- RTN was tried as a proxy and rejected for lower performance or no better correlation than HQQ (App. E, p.14); no numbers.
- CART and Gaussian-process predictors were tried and rejected for training time or no gain (App. E); no numbers.

## Findings buried in appendices

- 100 search iterations (2 h on 7B, 3 h on 13B) give essentially the same frontier as 400 (21 h, 29 h) (Table 10).
- NSGA-II hyper-parameters were chosen arbitrarily: "no single setting shows clear superiority" (App. D, p.14).
- Greedy search costs more than AMQ (10 / 43 h vs 7 / 16 h) and is worse (Tables 11-12).
- The broken GPTQ baselines on Llama 3.1 and the duplicated Qwen2.5 7B w3 rows (see above) are only visible in App. H.
- BitStack beats AMQ on average accuracy at Llama 3.1 70B 2.5 bits (74.51 vs 74.33) and Qwen2.5 7B 3.5 bits (72.62 vs 71.90).

## Contradictions with other work stated by the paper

- Against within-layer / group-wise mixed precision (SliM-LLM, Huang et al. 2024b): the paper claims it causes irregular memory access and "considerable inference latency with only marginal gains in quality" (Sec. 3.1, p.3; Fig. 5). Same criticism of LLM-MQ and CMPQ (Sec. 2.2, p.2).
- Against BitStack: reconstruction overhead slows inference notably, and search cost is much higher (Secs. 2.2, 4.2, 5.1).
- Against the framing that activation-dependent quantization is needed during design: an activation-independent proxy is claimed sufficient for ranking configurations (Sec. 3.3).
- No explicit disagreement with GPTQ/AWQ results is stated, though the tables show uniform w2g128 AWQ diverging.

## Limitations and open questions

Stated by the authors (p.9): other solvers for the NP-complete allocation problem may do better; weight-only (no activation quantization); rotation-based techniques not explored.

My open questions:
1. How well does HQQ ranking track AWQ/GPTQ ranking off the frontier and on models other than Llama 2 7B? No rank-correlation statistic is given.
2. How much of the low-bit gain is asymmetric clipping rather than allocation? An AWQ-asym uniform baseline at 3.25 bits and a uniform-with-outliers-at-4-bit baseline are missing.
3. Sensitivity of the found allocation to the calibration set, sample count and sequence length of the JSD objective is untested; only the pruning set is varied.
4. Would the allocation change if the final quantizer were GPTQ (which compensates error across columns and, sequentially, across layers) rather than AWQ? Fig. 6 suggests transfer, but only final PPL alignment is shown.
5. No comparison with other allocation methods that work at layer granularity (e.g. Hessian-trace or integer-programming allocation); the only allocation baselines are the authors' own one-shot and greedy heuristics limited to {2,4} bits.
6. At 3.25 and 4.0 bits the gains over uniform AWQ g128 are inside search noise; the method's value is concentrated below about 3 bits and in providing arbitrary intermediate budgets.
