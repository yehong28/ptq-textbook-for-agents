# FragCal — When Calibration Data Matter in Sub-4-Bit Language Model Quantization

## Identity (as printed, p.1)

- **Title:** "When Calibration Data Matter in Sub-4-Bit Language Model Quantization"
- **Authors:** Yehong Jiang (1,2, corresponding; work done during an internship at Intel), Yen-Kuang Chen (2), Xinmin Tian (2)
- **Affiliations:** 1 Massachusetts Institute of Technology; 2 Intel Corporation
- **Venue/date:** footer "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"; arXiv stamp `arXiv:2611.11079v1 [cs.LG] 8 Nov 2026`
- **Filename check:** `FragCal.pdf` matches. The title does not contain "FragCal"; the method introduced is **FragCal-DC**. arXiv id matches the one in the inbox index (2611.11079).

## Read coverage

- 47 pages total. Read in full from a pypdf text extraction: main text pp.1-10, references pp.10-13, appendices A-S pp.13-44, NeurIPS checklist pp.45-47.
- Figures 1-5 were read only as extracted axis/legend text and captions (no image inspection). Figure 1's per-method labels and p-values came out as two unaligned lists (see "Extraction caveats").
- Tables extracted cleanly, including the 96-row Table 11. Multi-column headers of Tables 2, 12-14, 18 were split across lines but column order is recoverable from the header sequence.
- No instructions addressed to a reader/agent were found in the PDF.

## Core problem

Data-dependent PTQ calibrates on generic text (Pile, C4, WikiText). Prior work (AWQ Fig. 8, OmniQuant Table A10, Williams & Aletras 2024) reports small calibration-source effects, mostly on perplexity or at 4 bits. The paper asks: **below 4 bits, when does task-informed calibration data recover downstream accuracy, for which quantizers, and where (which tasks) does recovery occur?** The quantizer's update rule is held fixed; only the calibration mixture changes (p.1, Sec. 3 p.3-4).

It is an empirical paper. There is no new quantization algorithm and no theory (checklist item 3: N/A, p.45).

## Mathematics

The paper has very little math; everything below is definitional.

**Block-wise objective (Eq. 1, p.3).** For calibration text $D$, unit $\ell$ with computation $f_\ell$, inputs $X_\ell(D)$, weights $W_\ell$, quantized $\hat W_\ell$:

$$L_\ell(\hat W_\ell; D) = \left\| f_\ell(W_\ell, X_\ell(D)) - f_\ell(\hat W_\ell, X_\ell(D)) \right\|_F^2 .$$

Calibration composition enters only through $X_\ell(D)$. The reconstruction unit and objective vary by method.

**Scalar-affine representation (p.3).** Per weight group, scale $\gamma>0$, integer offset $z$, integer codes $c$: $\hat w = \gamma (c - z)$.

**Gap closure (p.4).** $\mathrm{GC} = 100\,(A_{\text{FragCal}} - A_{\text{ctrl}})/(A_{\text{FP}} - A_{\text{ctrl}})$ percent. Two different aggregations are used and must not be mixed:
- Figure 1 and the App. B paired test: per-model GC, then averaged, $g_{m,j} = 100 (F_{m,j} - P_{m,j})/(R_m - P_{m,j})$ (p.17).
- Tables 3, 4: GC applied to panel-mean accuracies.

Consequence of the definition (the paper states it, p.15): as $A_{\text{ctrl}} \to A_{\text{FP}}$ the denominator vanishes and GC explodes for tiny pp changes. Example from Table 11: SR-V2 Llama-2-7B W4, $\Delta=-0.18$ pp gives GC $=-155.4\%$; GPTQ Llama-2-7B W4, $\Delta=-0.72$ pp gives GC $=-118.6\%$ (p.14-15). W4 GC values are therefore not interpretable on their own.

**Statistics (p.4).** Four paired-seed differences averaged per model, then across models; 95% Student-t intervals across models; exact two-sided model-level sign-flip tests. With $n$ models the smallest attainable two-sided sign-flip p is $2/2^n$: 0.03125 for $n=6$, 0.0625 for $n=5$ (p.5). Figure 1 p-values are unadjusted two-sided one-sample t-tests against zero mean GC.

**W3 class contrast (App. B, p.18).** With $d_{m,j}$ the W3 pp gain for method $j$ on model $m$:

$$c_m = \tfrac12 (d_{m,\text{SRV2}} + d_{m,\text{OQ}}) - \tfrac12 (d_{m,\text{GPTQ}} + d_{m,\text{AWQ}}).$$

**Scale CV and sensitivity (App. R.1, p.38).** For the vector $s$ of per-group scales in a linear module:

$$c(s) = \frac{\sigma(s)}{|\mu(s)| + 10^{-12}}, \qquad d_{\ell k} = \frac{|c(s_{\text{FragCal},\ell k}) - c(s_{\text{Pile},\ell k})|}{|c(s_{\text{Pile},\ell k})| + 10^{-9}} ,$$

population SD, averaged over matched modules $\ell$, then over seeds $k$. Table 9 reports the ratio of method means (SR-V2 / GPTQ), not the mean of module-level ratios. Signed scales are not converted to magnitudes, so cancellation (notably Phi-3) limits comparability.

**Fixed-code scale flattening (App. R.3, p.42).**

$$s_\alpha[g,c] = \operatorname{sign}(s[g,c]) \left( (1-\alpha)\,|s[g,c]| + \frac{\alpha}{G} \sum_{g'=1}^{G} |s[g',c]| \right),$$

codes and zero points fixed. $\alpha=1$ equalizes within-channel scale magnitudes.

**GPTQ input second moment (App. Q, p.37).** $H = \frac1n \sum_{i=1}^n X_i X_i^\top$, compared between Pile-128 and FragCal via $\|\Delta H\|_F / \|H_{\text{Pile}}\|_F$ and cosine similarity of the 1st and 3rd eigenvectors.

**Objective change (App. H, p.26).** $\Delta(\%) = 100 (L_{\text{FragCal}}/L_{\text{Pile}} - 1)$.

## Algorithm (pseudocode)

Reconstructed from Sec. 3 (p.4), App. D (p.19-20), App. E (p.20-22), App. F.3 (p.23).

```
# Stage A: fragility ranking (exploratory, single seed)
for model in {Llama-2-7B, Mistral-7B, Qwen2.5-7B-Inst, Qwen3-1.7B, Qwen3-8B}:   # Phi-3 NOT in selection panel
    q = SR-V2(model, W2, group=16, calib=Pile, seed=42)
    for task in ten_tasks: retention[model][task] = acc(q, task) / acc(FP, task)
fragile = 3 lowest mean-retention families  -> MMLU, ARC-Challenge, HellaSwag   # Table 19

# Stage B: dose sweep (SR-V2 W2G128, seed 42, 5 models)
for supplement in {ARC/OBQA-train, MMLU-aux-train, HellaSwag-train}:
    for k in {16, 32, 64}: evaluate Pile-128 + k supplement docs                 # Table 20
size[supplement] = across-model MEDIAN of per-model dose recommendations
                   (target-task saturation and non-target degradation; not argmax of pooled mean)

# Stage C: build FragCal-DC (prep_fragcal.py --seed S), 208 raw documents
docs  = 128 Pile-10k docs (kept whole, each >= 8,000 chars)
docs += 32 MMLU auxiliary_train docs
docs += 32 docs from combined ARC-Challenge/ARC-Easy/OpenBookQA train pool
docs += 16 HellaSwag train docs
# short QA items are concatenated to a 12,000-char running target BEFORE subsampling
# QA rows end with "Answer: X) text"; HellaSwag rows append the correct ending
# ablations: --wrong-answers (uniform incorrect option/ending), --no-answers (drop Answer line;
#            HellaSwag rendered as an all-endings "Possible continuations" list)

# Stage D: paired evaluation
for model, method, width, seed in grid(seeds={42,123,456,789}):
    q_ctrl = quantize(model, method, width, calib=Pile-200[seed])     # same FP start, same config
    q_frag = quantize(model, method, width, calib=FragCal-DC[seed])
    delta[model][seed] = AVG10(q_frag) - AVG10(q_ctrl)                # lm-eval 0.4.11, ten tasks
report mean over seeds within model, then over models; t-interval + sign-flip over models
functional filter: keep (model, method, width) only if 4-seed generic-calibration AVG > 0.35
```

## Setup

- **Models (p.3):** Qwen3-1.7B, Qwen3-8B, Llama-2-7B, Mistral-7B-v0.1, Qwen2.5-7B-Instruct, Phi-3-mini-4k-instruct; Llama-3.1-70B as a scale case. Probes outside aggregates: Mixtral-8x7B-Instruct, Gemma-2-9B, Mistral-7B-Instruct, Llama-2-7b-chat.
- **Tasks (p.3):** ARC-Challenge, ARC-Easy, BoolQ, HellaSwag, LAMBADA, MMLU, OpenBookQA, PIQA, TruthfulQA MC1, WinoGrande; AVG is the unweighted mean. Length-normalized accuracy for ARC-C, HellaSwag, OpenBookQA; plain accuracy otherwise (p.23).
- **Methods (Table 1, p.4):** RTN (data-free), RTN-opt (SR-V2 scale-search init, zero iterations), AWQ, GPTQ as "single-pass"; OmniQuant (**LWC only, LET disabled**, 20 epochs), SignRound V2 (200 iterations), AQLM (W2-equivalent, 1x16g8) as "iterative".
- **Formats:** W2/W3/W4, group size 128 for scalar quantizers. AQLM approx. 2 bits before overhead.
- **Implementation (App. F.2, p.22):** GPTQModel 6.1.0-dev, symmetric, no activation ordering, damping 0.05 (+0.01 increments); AWQ with zero points, fake-quantized backend; OmniQuant LWC lr 0.01; AutoRound 0.12.0 with "algorithm extension enabled"; AQLM up to 100 epochs, beam size 1, relative-MSE tolerance 0.01, up to 5 fine-tuning epochs. Phi-3 BF16, other five FP16.
- **Hardware (p.22):** Intel Data Center GPU Max 1550 (Ponte Vecchio), PyTorch 2.10.0+xpu, transformers 5.5.0, lm-eval 0.4.11.

## Calibration setup and calibration-sensitivity evidence

**Datasets and counts**
- Controls: Pile-10k (`NeelNanda/pile-10k`), "Pile-128" and "Pile-200" = 128 / 200 *requested* samples (p.4).
- FragCal-DC: 208 raw documents = 128 Pile + 32 MMLU aux-train + 32 ARC-C/ARC-E/OBQA train + 16 HellaSwag train (Table 22, p.20). Four seed variants s42/s123/s456/s789 with SHA-256 hashes (p.21); pinned HF revisions (p.21).
- Seeds: {42, 123, 456, 789}, paired (p.4).

**Sequence length (App. F.2, p.22):** 512 tokens for AWQ and OmniQuant; 2048 for GPTQ, SR-V2, RTN-opt; AQLM 2048.

**Effective counts are not matched (App. A, p.15)** — this is the main caveat on every comparison:
- AWQ at W4: 19 Pile controls have 90-104 blocks, five have 200 blocks (four Phi-3 seeds, Mistral seed 456, which uses 98 blocks at W2/W3 and 200 at W4). All FragCal runs have 208 blocks.
- OmniQuant: 200 control blocks vs 208 FragCal.
- RTN-opt: 20 W4 control configs outside Phi-3 do not record sample counts.
- AQLM: 200/200 requested for Llama-2, Mistral, Phi-3; 200 Pile vs 208 FragCal for the three Qwen models.
- Pile-128 control yields 110-121 valid sequences after tokenization/filtering (p.19).
- SR-V2 batch size is recorded in only 72 of 144 dense configs, values 1 or 4 (p.22).
- Character targets do not guarantee a 2048-token sequence (p.21).

**Volume control (App. M.1, Table 41, p.32):** SR-V2 Pile-128 to Pile-200 changes the five-model mean by -0.05 pp (W2), +0.02 (W3), +0.02 (W4); per-model range at W2 is -0.52 (Llama-2) to +0.54 (Qwen3-1.7B). The paper says this cannot eliminate the volume confound because reference scores and seed pairings are not verified against the primary panel. Phi-3 WikiText-2 PPL, Pile-128 vs Pile-200: 20.10 vs 20.03 (W2), 11.19 vs 11.17 (W3), 9.90 vs 9.84 (W4).

**Seed variability (App. G)**
- GPTQ W3 generic-Pile seed SD 0.0013-0.0056, CV 0.22%-1.25% (Table 24, p.25).
- SR-V2 W2 FragCal seed SD 0.0007-0.0041 (Table 25, p.25).
- OmniQuant W2 Pile seed SD 0.0005-0.0105 (Table 26, p.26).
- Typical seed SD: GPTQ W3 0.0024; OmniQuant 0.0031 / 0.0023 / 0.0011 at W2/W3/W4; SR-V2 W2 0.0030 (Table 27, p.26).
- SR-V2 W2 gains are positive in all 20 model-seed pairs of the five-model panel, from +0.09 (Q2.5-7B s456) to +2.91 (Qwen3-1.7B s456) (Table 23, p.24-25).

**Headline sensitivity result (Table 3, p.5), FragCal-DC minus Pile-200, designated widths**

| Method | Format | n | Pile-200 AVG | FragCal AVG | Delta pp | 95% CI | GC % |
|---|---|---|---|---|---|---|---|
| RTN-opt | W2G128 | 6 | 0.3853 | 0.3847 | -0.05 | [-0.29, +0.19] | -0.2 |
| AWQ | W3G128 | 6 | 0.6053 | 0.6049 | -0.04 | [-0.36, +0.28] | -1.0 |
| GPTQ | W3G128 | 6 | 0.5747 | 0.5770 | +0.23 | [-0.91, +1.37] | +3.4 |
| OmniQuant | W2G128 | 5 | 0.4225 | 0.4403 | +1.78 | [+1.28, +2.27] | +8.2 |
| SR-V2 | W2G128 | 6 | 0.5367 | 0.5550 | +1.83 | [+0.91, +2.75] | +17.3 |
| AQLM | W2-equiv. | 6 | 0.5906 | 0.5980 | +0.73 | [-0.14, +1.61] | +14.1 |

Positive model means: SR-V2 6/6, OmniQuant 5/5, AQLM 5/6, GPTQ 3/6, AWQ 4/6, RTN-opt 2/6 (p.5). Sign-flip p: SR-V2 0.03125, OmniQuant (n=5) 0.0625. Including the collapsed Mistral cell, OmniQuant W2 becomes +1.20 pp, CI [-0.34, +2.73] (p.5, p.19).

## 2-bit vs 3-bit vs 4-bit

**Generic-calibration baseline scan (Table 2, p.5; six-model mean AVG, seed 42 except SR-V2 W4)**

| Width | FP | RTN | RTN-opt | AWQ | GPTQ | OmniQuant | SR-V2 | AQLM |
|---|---|---|---|---|---|---|---|---|
| W2G128 | 0.643 | 0.314 | 0.386 | 0.308 | 0.306 | 0.388 | 0.536 | 0.596 |
| W3G128 | 0.643 | 0.550 | 0.594 | 0.603 | 0.576 | 0.604 | 0.623 | n/a |
| W4G128 | 0.643 | 0.627 | 0.631 | 0.635 | 0.638 | 0.634 | 0.633 | n/a |

- **W2:** all 12 GPTQ/AWQ model cells are at or below 0.35 ("collapsed") and so is OmniQuant Mistral (0.320); all six SR-V2 and AQLM cells are functional (Table 18, p.18). GPTQ and AWQ at W2 are below data-free RTN on the panel mean (0.306, 0.308 vs 0.314).
- **W3:** everything functional; spread across methods 0.576 (GPTQ) to 0.623 (SR-V2).
- **W4:** all within 0.627-0.638 of FP 0.643.

**Calibration response by width (Table 4, p.6; Delta pp / GC %)**

| Method | W2G128 | W3G128 | W4G128 |
|---|---|---|---|
| RTN-opt | -0.05 / -0.2 | -0.02 / -0.4 | -0.02 / -2.2 |
| AWQ | +0.02 / +0.0 | -0.04 / -1.0 | -0.03 / -4.4 |
| GPTQ | -0.44 / -1.3 | +0.23 / +3.4 | -0.07 / -5.7 |
| OmniQuant | +1.78 / +8.2 (n=5) | -0.05 / -1.4 | -0.08 / -9.7 |
| SR-V2 | +1.83 / +17.3 | +0.36 / +17.3 | +0.01 / +2.4 |
| AQLM | +0.73 / +14.1 | n/a | n/a |

- The calibration effect is essentially a **2-bit phenomenon for iterative methods**. At W3 only SR-V2 keeps a positive mean (+0.36 pp); OmniQuant's W2 gain vanishes at W3 (-0.05). At W4 all means are within +/-0.08 pp.
- SR-V2 GC is 17.3% at both W2 and W3 (same proportional recovery of a much smaller gap).
- **Matched W3 (Sec. 5.2 p.6, App. B p.17-18):** SR-V2 vs AWQ per-model GC, paired t(5)=3.40, one-sided p=0.010 (two-sided 0.019) — but with method-specific controls (AWQ Pile-200; SR-V2 Pile-128 except Phi-3). On common Pile-200 pp gains: SR-V2 minus AWQ +0.40 pp, CI [-0.10, +0.90], sign-flip p=0.09375. Class contrast (SR-V2+OmniQuant vs GPTQ+AWQ) +0.06 pp, CI [-0.68, +0.80], p=0.875, 3/6 positive; per-model values range from -1.17 (Qwen3-8B) to +0.77 (Llama-2-7B) (Table 17, p.18). **No W3 class advantage is established.**
- **Per-model heterogeneity (Table 11, p.14-15):** GPTQ W3 ranges from -0.98 (Mistral) to +1.62 (Qwen3-8B); GPTQ W2 from -1.93 (Qwen3-8B) to +0.77 (Llama-2); SR-V2 W2 from +0.54 (Q2.5-7B-Inst) to +2.97 (Phi-3); SR-V2 W3 from -0.15 (Qwen3-8B) to +1.02 (Llama-2).
- **70B (Table 5 p.6, App. O p.34-36):** Llama-3.1-70B W2G128, BF16 ref 0.7215, data-free RTN 0.2972.

| Method | Seeds | Pile-200 | FragCal | Delta pp | GC % |
|---|---|---|---|---|---|
| RTN-opt | 4 | .3213 | .3239 | +0.26 | +0.6 |
| AWQ | 1 | .322 | .321 | -0.1 | -0.3 |
| GPTQ | 4 | .3665 | .3899 | +2.33 | +6.6 |
| SR-V2 | 4 | .659 | .668 | +0.86 | +13.8 |

  GPTQ W2 is functional at 70B (just above 0.35) and responds more than SR-V2 in pp; this breaks the "single-pass does not respond" reading of the small-model panel. 70B W3 (seed 42 only, Table 50 p.36): AWQ +0.19, GPTQ +0.12, SR-V2 +0.32 pp, all baselines above 0.62 (.6975 / .6804 / .7074).
- **W2A8 extension (Table 60, p.44, AutoRound, four seeds):** Phi-3 W2A8G128 +3.00 [+0.99, +5.01]; Mistral W2A8G128 +2.25 [+1.93, +2.57]; Phi-3 MXINT W2A8G32 +3.29 [+1.44, +5.15]; Mistral MXINT W2A8G32 +3.10 [+1.59, +4.62].
- **Figure 1 (p.2), common W2:** per-model GC bubbles; iterative methods recover more of the gap than single-pass, but GPTQ/AWQ W2 baselines are collapsed, which is why the paper moves to designated widths.

## Where the gain occurs; controls

- **Task concentration (Table 6, p.7; SR-V2 W2, five models, Pile-200):** fragility-selected tasks (MMLU, ARC-C, HellaSwag) +3.86 pp [+1.25, +6.46], 5/5; strict non-targeted (excludes those plus ARC-E, OBQA) +0.20 pp [-0.78, +1.18], 4/5; within-model difference +3.65 [+0.67, +6.64]. Per model (Table 10, p.13): Llama-2 +5.05 / -1.19; Mistral +5.68 / +0.52; Q2.5-7B +0.71 / +0.47; Qwen3-1.7B +5.13 / +0.75; Qwen3-8B +2.72 / +0.46.
- **Figure 2 (p.7):** target/other GC ratios printed as 1.9x, 5.6x, 1.2x; which method each bracket belongs to is not recoverable from the extracted text.
- **Answer designation (Table 7, p.8; SR-V2 W2, five models):** correct +1.60 [+0.66, +2.55]; wrong +1.44 [+0.52, +2.37] (90.0% retained); no designation +0.88 [+0.38, +1.39] (54.9%). RTN-opt FragCal -0.04 [-0.35, +0.28]. Six-model version with method-specific refs: +1.93 / +1.75 / +1.19, i.e. about 91% and 62% (Table 16 and text, p.17). Options, including the correct one, are still present in the wrong/no-designation variants.
- **Random QA (Table 57, p.43):** +1.46 vs FragCal +1.93 (six models; Pile-128 refs for five, Pile-200 for Phi-3); 18/24 vs 24/24 positive model-seed pairs. Random QA beats FragCal on Llama-2 (+1.91 vs +0.92) and Mistral (+3.45 vs +2.86), loses on Q2.5-7B (-0.86 vs +0.41). Random QA mixture is 66-69% MMLU, 26-28% HellaSwag, 5.2-6.3% ARC/OBQA, no Pile anchor.
- **Alternative recipes (Table 56, p.43; SR-V2 W2, five models):** FragCal advantage +2.01 over Diversity-DC [+0.08, +3.94]; +1.11 over LSA-DC [-0.17, +2.38]; +2.55 over ArXiv-OOD [+1.32, +3.77]. OmniQuant (three models): +1.42, +1.01, +2.65.
- **Cross-family transfer (Tables 21 p.20, 58 p.44):** ARC/OBQAx32 supplement raises MMLU by +6.87 pp vs +5.65 for MMLUx32 itself (seed 42). Four-seed replication: ARC/OBQA advantage on MMLU +1.50 pp, bootstrap CI [+0.67, +2.46], 5/5 models, 19/20 seed pairs.
- **Dose response (Table 20, p.20):** ARC/OBQA +1.27 / +1.60 / +1.19 at +16/+32/+64 docs; MMLU +0.27 / +0.39 / +0.64; HellaSwag +0.77 / +0.30 / +0.49. Non-monotone for two of three.
- **Fragility ranking (Table 19, p.19; W2G16 seed 42 FP retention):** MMLU 78.2%, ARC-C 84.3%, HellaSwag 86.0%, OBQA 89.7%, LAMBADA 91.1%, TruthfulQA 91.3%, ARC-E 92.6%, PIQA 95.3%, WinoGrande 95.8%, BoolQ 95.9%.
- **Out-of-suite tasks:** GSM8K 8-shot (Table 40, p.31): SR-V2 W2 .056 (Pile-128) / .058 (Pile-200) / **.048 (FragCal)**, i.e. FragCal is worse; W3 .139 / .135 / .142; RTN-opt W2 .0006 / .0008. GPQA-Diamond, IFEval, BBH pooled (Table 45, p.34): AWQ +0.008 (48 cells), GPTQ +0.002 (72), OmniQuant -0.005 (62), AQLM -0.002 (20); SR-V2 not included.
- **Instruction-tuned variants (Table 39, p.31; SR-V2 W2, Pile-128 ref):** Mistral base +2.85 (GC 27.9%), Mistral-Instruct +1.68 (22.5%), Llama-2 base +0.93 (11.4%), Llama-2-chat +1.54 (22.3%).
- **Gemma-2-9B (App. F.5, p.24):** OmniQuant W2 five-task mean falls 0.6332 to 0.5770 with FragCal (**-5.62 pp**). AWQ degenerate (TruthfulQA 1.0, LAMBADA 0). AQLM not run (projected ~270 GPU-hours per pair).
- **Mixtral-8x7B-Instruct W3G128, ARC-C only (p.44):** SR-V2 0.6305 to 0.6408 (+1.02 pp, SD 0.39); GPTQ 0.6165 to 0.6026 (-1.39 pp, SD 0.30); BF16 0.6502.

## Reconstruction error vs accuracy; mechanism probes

- **Fixed-reference MSE (Table 8 p.9, Table 31 p.27-28; 128 Pile-10k samples, seed 999):**

| Method | n | Delta MSE % | Delta acc pp | Mismatch |
|---|---|---|---|---|
| AWQ | 6 | +7.80 | -0.04 | 4/6 |
| GPTQ | 6 | +3.90 | +0.23 | 2/6 |
| OmniQuant | 5 | -0.22 | +1.78 | 3/5 |
| SR-V2 | 6 | -5.12 | +1.83 | 2/6 |
| AQLM | 6 | +5.76 | +0.73 | 5/6 |

  Seed coverage for MSE is uneven: all four seeds for GPTQ/AWQ, **seed 123 only for SR-V2, seed 42 only for OmniQuant and AQLM** (except Phi-3 cells) (p.27). SR-V2 extremes: Phi-3 -24.25% MSE with +2.97 pp; Qwen2.5-7B +8.82% MSE with +0.54 pp.
- **Method-specific objectives on their own calibration data (Table 28, p.26):** RTN-opt -0.05, AWQ +7.80, **GPTQ -75.13**, OmniQuant -9.31, SR-V2 -3.74, AQLM +5.63 (%). GPTQ's Hessian-weighted loss drops 64-74% (five models) when calibrated on FragCal (Tables 29-30, p.27) while its fixed-reference MSE rises and accuracy barely moves — own-data loss is not comparable across calibration sets.
- **SR-V2 final loss (Table 32, p.28):** Qwen3-1.7B -7.0%, Llama-2 +16.7%, Mistral 0.0%, Q2.5-7B -3.0%, Qwen3-8B -4.9%. Loss magnitudes span 0.11 (Mistral) to 939 (Qwen3-1.7B).
- **Optimizer variant (Table 34, p.29):** DM-SignSGD lowers calibration loss by 6.3-29.7% in four configs; accuracy changes -0.69 to +0.57 pp.
- **Second pass (Table 35, p.29):** pass-2 loss about 1e-4 of pass 1 (10,000-12,000x lower), 15/20 cells lose accuracy, median -0.26 pp, 1/20 gains at least 0.5 pp. Pass 2 starts from the already quantized checkpoint, so the target changes.
- **Iteration count (App. J, p.29-30; SR-V2, Pile-128):** accuracy at i=10/50/100/200, e.g. Q2.5-7B .322/.568/.589/.603, Qwen3-8B .304/.547/.559/.570 (Table 36). 84-91% of the 10-to-200 gain arrives by i=50 (Table 38). FragCal response by iteration (Table 37): Qwen3-1.7B +0.2/+1.8/+2.6/+2.9; Mistral -3.5/+2.6/+2.8/+3.0; Phi-3 -2.0/+2.7/+2.7/+3.4; Llama-2 +2.2/+1.5/+1.8/+0.9; Q2.5-7B +0.6/+0.0/-0.2/+0.4; Qwen3-8B +1.8/+1.2/+1.6/+1.6. These tables use a different metric selection from the primary panel and are labelled "historical".
- **Held-out CE proxy (Table 44, p.33):** WikiText CE reduction vs accuracy gain across five SR-V2 W2 model means, Pearson r=0.778, permutation p=0.083; mean reduction 0.03914 nats/token, bootstrap CI [-0.00115, +0.08759]; 20-cell r=0.234.
- **WikiText-2 PPL (Table 42, p.32; SR-V2 W2, Pile-200 to FragCal):** Qwen3-1.7B 70.9 to 63.4; Llama-2 12.4 to 12.4; Mistral 13.1 to 12.5; Q2.5-7B 23.1 to 23.0; Qwen3-8B 29.8 to 28.7. Multi-method W3 (Table 43, p.33): GPTQ Qwen3-1.7B worsens by 18.5 PPL units (Pile 53.0), GPTQ Qwen3-8B improves by 1.6.
- **Scale sensitivity SR-V2/GPTQ (Table 9, p.9):** Llama-2 16.4x / 68.1x / 164.5x; Qwen3-1.7B 15.8x / 24.8x / 41.5x; Phi-3 1.2x / 4.8x / 4.2x at W2/W3/W4. Largest at W4 where accuracy gains are smallest, so not a predictor.
- **Scale trajectories (Table 53, p.39; Llama-2, SR-V2, Pile):** final CV 0.0281 / 0.0261 / 0.0234 and CV growth 0.0246 / 0.0226 / 0.0200 at W2/W3/W4; top-5 layer overlap 0.75 / 0.85 / 0.85.
- **Scale flattening (Table 54, p.42; Llama-2 SR-V2 W3, LAMBADA):** alpha=0 0.7082; 0.1 0.7072; 0.25 0.6982; 0.5 (seed 42) 0.6499; 1.0 0.0000; Pile control 0.7197. Llama-3.1-70B W2 AVG 0.6683 to 0.2954 under full flattening.
- **Hessian spot check (Table 52, p.38; 18 comparisons, seed 42):** mean relative Frobenius change 26.8% (7.0-52.4%); cos of top eigenvector 0.977 mean (>0.93 in 18/18); cos of 3rd eigenvector 0.632 mean (<0.5 in 7/18). Largest change Llama-2 layer 15 gate_proj 52.4%.

## Cross-layer / cross-block error interaction and propagation

The paper does **not** analyse cross-layer error propagation directly. What it offers that bears on it:

- Reconstruction is block-wise (Eq. 1) and the unit differs by method; no experiment varies the unit or measures accumulated error across depth.
- **Local objective vs end-to-end accuracy decouple** (Table 8, Tables 34-35): lower local loss, including a 1e4x lower second-pass loss, does not give higher task accuracy. The Discussion (p.10) frames this as local approximation quality versus decisions of the complete model.
- **Depth-resolved Hessian change** (Table 52, p.38): gate_proj second moments shift more than q_proj and more at mid/final layers (Llama-2: layer 0 q_proj 7.0%, layer 15 gate_proj 52.4%, layer 31 41.2%/41.8%), i.e. calibration-distribution shift grows with depth in the three models checked. The paper does not interpret this as propagation.
- **GPTQ Mistral-7B W3 Hessian collapse** (Table 30 footnote, p.27): RTN fallback on 11-91% of layer-modules per seed with Pile and 71-91% with FragCal — a calibration-dependent numerical failure in sequential quantization.
- Scale-CV top-5 layer overlap early vs late in optimization (0.75-0.85, Table 53) is descriptive only.
- The multi-pass probe is the only experiment where quantized-input statistics feed a subsequent quantization, and it hurts.

## Compute cost (App. F.4, p.23)

- Single PVC tile, 7B model, W2G128: RTN <1 min; RTN-opt ~5 min; AWQ ~20 min; GPTQ ~45 min; OmniQuant ~35 min; SR-V2 ~35 min; AQLM ~6-24 h. Applying FragCal = one re-quantization (~1 h for SR-V2 on 7B).
- Total research budget estimated ~3,000 PVC tile-hours.
- Recorded W4 evaluation subtotal: 142 of 144 runs, 154.80 h (AWQ 21.93, GPTQ 108.82, OmniQuant 24.05); per-run 16.0-34.2, 46.5-189.7, 18.4-42.5 minutes.

## Hidden assumptions and implementation tricks

- The "functional" cut at AVG > 0.35 is an absolute-accuracy threshold on this task mix, chosen descriptively; at 0.40 only two OmniQuant W2 models remain (mean response ~+1.93 pp) (p.19).
- Designated-width comparison confounds method class with bit width (single-pass at W3, iterative at W2), baseline accuracy, parameterization and implementation; the paper says so (p.6, p.10).
- "OmniQuant" is LWC-only without LET; "SR-V2" is AutoRound 0.12.0 with post-publication changes, including a **per-group signed-scale choice between two two-bit grids** (p.37). RTN-opt is SR-V2's scale-search init, so it is not an independent single-pass method.
- FragCal selection used W2**G16** seed 42 on five models; evaluation is G128. Phi-3 was outside the selection panel but inside evaluation.
- Sizes 32/32/16 are across-model medians of per-model recommendations, not the pooled optimum in Table 20 (MMLU best 64, HellaSwag best 16).
- Controls differ across analyses: Pile-200 for the cross-method panel; Pile-128 for dose sweep, Figure 2 (SR-V2), iteration sweep, instruction-variant table, Random-QA panel (five models), App. P.
- XPU workarounds: GPTQ Cholesky offloaded to CPU because of NaN failures; `torch.compile` disabled; single-tile execution (p.22).
- Llama SR-V2 evaluation explicitly enables BOS (p.23). FP loading dtype unrecorded for five of six models in the width scan (Table 15 caption, p.17).
- Anomalies kept or dropped without imputation: GPTQ Llama-2 W4 scan entry dropped for TruthfulQA = 1.0 (Table 14); OmniQuant Mistral W2 seed 456 anomalous TruthfulQA (Table 26, Table 33 footnote).

## Buried in appendices

- GPTQ and AWQ at W2G128 sit **below data-free RTN** on several models (Table 12, p.16), e.g. Mistral RTN .352 vs AWQ .298, GPTQ .306.
- Absolute SR-V2 numbers are much higher than the published SignRound V2 v1: Llama-2-7B W2G128 five-task mean 64.73 vs 57.88 published (+6.85); four tasks excluding HellaSwag 63.51 vs 60.30 (+3.21). GPTQ 39.08 vs 41.56; OmniQuant 45.22 vs 46.98; AWQ 35.89 vs 34.74; unquantized 68.59 vs 64.66 (five-task, HellaSwag scoring differs) (Table 51, p.37).
- GSM8K gets worse with FragCal at W2 (0.058 to 0.048) (Table 40).
- Gemma-2-9B OmniQuant W2 loses 5.62 pp with FragCal (p.24). LWC probes there: 5 to 40 epochs at seq 512 raises the five-task mean 0.5079 to 0.5712; context 1024 to 2048 at 20 epochs raises 0.5537 to 0.5698.
- Item overlap exists between FragCal files and evaluation sets (Table 59, p.44): seed 42: MMLU 1, ARC-C 1, ARC-E 1, OBQA 3, HellaSwag 2; seed 123: 0/4/1/7/0; seed 456: 0/2/1/6/0; seed 789: 3/3/2/6/0. Not verified as full duplicates; no exclusion analysis.
- Code release is the construction script only; the quantization/evaluation stack is not released (checklist item 5 answered "No", p.45).
- 70B SR-V2 per-task: MMLU +2.95 pp over four seeds (p.35); 70B GPTQ W2 FragCal seed SD 0.0110 vs Pile 0.0064 (Table 49).

## Contradictions with other work that the paper itself states

- AWQ (its Fig. 8) and OmniQuant (its Table A10) report small cross-source perplexity changes at 3-4 bits; Williams & Aletras report often-small mean-accuracy differences at 4-bit GPTQ/SpQR. The paper positions its W2 results as outside those regimes ("leave task-informed recovery below four bits unresolved", p.3), and its own W4 results agree with them (all means within +/-0.08 pp).
- Its own 70B result contradicts its small-panel pattern: GPTQ responds at W2 when functional (p.6, p.10).
- Reproduced SR-V2 exceeds the published v1 numbers; attributed tentatively to the newer AutoRound implementation, not isolated (p.37).
- Internally, pairwise GC at W3 favours SR-V2 over AWQ (p=0.010) while the common-control pp class contrast is null (p=0.875); the paper flags both (Table 55, p.42).

## Limitations and open questions

Stated (p.10 and throughout): optimizer class coupled to width, baseline, parameterization and implementation; six related models; no code generation or multi-turn dialogue; recipe ranking and allocation selected on one seed and overlapping models; overlap effect unresolved; token budgets unmatched; no broad transfer.

Reader's observations (derived from the PDF, not claimed by the authors):
- Table 28's AWQ "method-specific objective" change (+7.80%) is identical to AWQ's fixed-reference MSE change in Table 8 (+7.80%); AQLM is +5.63 vs +5.76. Either AWQ's objective was evaluated on the fixed reference in both tables or a number was reused; the text does not say.
- Table 28 gives SR-V2 W2 objective change -3.74%, but the five per-model values in Table 32 (-7.0, +16.7, 0.0, -3.0, -4.9) average to about +0.4%; coverage (Phi-3, seeds) presumably differs, unexplained.
- Fixed-reference MSE for SR-V2 uses one seed (123) against four-seed accuracy means, so the "SR-V2 MSE falls 5.12% while accuracy rises" row is thin.
- Selection (Table 19) and evaluation share five of six models and the same ten tasks; there is no held-out model or task family for the recipe apart from Phi-3 and 70B, and the out-of-suite tasks (GSM8K) go the wrong way at W2.
- The wrong-answer control keeps all options, so "task format/content exposure" vs "item memorization" is still not separated.
- Open: does the W2 effect persist with matched token budgets; with LET-enabled OmniQuant; with QuIP#/SpQR-style methods (excluded, p.3); and is the 70B GPTQ response a headroom effect near the collapse boundary?

## Extraction caveats

- Figure 1 (p.2): the legend lists "RTN-opt (60%), AWQ (48%), GPTQ (49%), OmniQuant (63%), SignRound V2 (83%), AQLM (92%)" and separately p = 0.61, 0.87, 0.95, 0.001, <0.001, 0.027. The bracketed percentages are probably the FP-retention bubble annotations and the p-values are probably in the same method order, but neither pairing is confirmed by the text. No numeric GC means are printed for Figure 1.
- Figure 2 (p.7): ratios 1.9x, 5.6x, 1.2x are not attributable to specific methods from the text.
- Figures 3-5 (p.39-41): only axis text extracted; Figures 4 and 5 text is triplicated in the extraction.
- App. Q formula and App. R formulas extracted in linearized form; reconstructed above from context.
