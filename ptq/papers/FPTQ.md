# FILENAME MISMATCH: `FPTQ.pdf` is NOT the FPTQ paper. It is SignRound.

- **File read:** `ptq/inbox/pdf/FPTQ.pdf` (text: `ptq/inbox/text/FPTQ.txt`)
- **Title on page 1:** "Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs" (SignRound)
- **What the filename suggests:** "FPTQ: Fine-grained Post-Training Quantization for Large Language Models" (arXiv 2308.15987, Meituan). That paper appears to be in `ptq/inbox/pdf/FPTQ-verified.pdf` / `ptq/inbox/text/FPTQ-verified.txt` (only its first header lines were checked to confirm the mix-up; it was NOT read for this note).
- **Coordinator action needed:** this note should be treated as the SignRound note (consider renaming to `SignRound.md`); FPTQ itself still needs a reader on `FPTQ-verified.pdf`.

---

## Bibliographic data (as printed in the PDF)

- **Title:** Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs
- **Authors:** Wenhua Cheng*, Weiwei Zhang, Haihao Shen, Yiyang Cai, Xin He, Kaokao Lv, Yi Liu (*correspondence: wenhua.cheng@intel.com)
- **Affiliation:** Intel
- **arXiv:** 2309.05516v5 [cs.CL], 8 Oct 2024 (page 1 margin stamp)
- **Venue:** not printed in the PDF. The paper has ACL-style "Limitations" and "Ethics Statement" sections (p. 9). [FROM MEMORY] Published in Findings of EMNLP 2024.
- **Code:** https://github.com/intel/auto-round (p. 1)

## Read coverage

- 19 PDF pages (page count confirmed with pypdf). All 19 read via the page-marked text file.
- Main text pp. 1-9; references pp. 9-12; Appendix A (quantization cost, p. 12), Appendix B (parameter distributions, p. 12 + Figure 2 p. 17), Appendix C (more results, pp. 12-19, Tables 10-15) all read.
- Figures 1 (p. 3) and 2 (p. 17) are images: only captions and axis-panel titles were available in text. Figure 2's histograms were not visually inspected.
- Tables extracted cleanly enough to read, but cells are line-broken; Table 14 (p. 18) is a multi-panel table flattened to one column, read by position (Wiki2 / PTB / C4 / Wiki order). Numbers below were transcribed from that flattened order; verify against the PDF before quoting Table 14 in print.

## Core problem

Weight-only PTQ of LLMs at 2-4 bits with uniform (asymmetric, per-group) quantizers and no inference overhead. RTN rounds each weight independently, ignoring weight-weight and weight-activation correlation. AdaRound-style learned rounding relies on a second-order Taylor approximation, which the authors argue is inaccurate because the rounding perturbation is scaled by `s` at dequantization and can be large (p. 2, p. 3). SignRound learns a rounding offset plus clipping scales per block using signed gradient descent for only 200 steps.

## Mathematics

Baseline quantize-dequantize (Eq. 1, p. 3):

$$\widetilde{W} = s \cdot \mathrm{clip}\!\left(\left\lfloor \frac{W}{s} + zp \right\rceil,\, n,\, m\right),\quad n,m\in\mathbb{N}$$

Scale (Eq. 2, p. 4):

$$s = \frac{\max(W) - \min(W)}{2^{bit}-1}$$

Learnable rounding offset $V$ (Eq. 3, p. 4), same shape as $W$:

$$\widetilde{W} = s \cdot \mathrm{clip}\!\left(\left\lfloor \frac{W}{s} + zp + V \right\rceil,\, n,\, m\right)$$

Learnable clipping $\alpha,\beta\in[0,1]$ (Eq. 4, p. 4):

$$s = \frac{\max(W)\cdot\alpha - \min(W)\cdot\beta}{2^{bit}-1}$$

Objective, block-wise output reconstruction (Eq. 5, p. 4):

$$\min_{\alpha,\beta,V}\ \lVert WX - \widetilde{W}X \rVert_F^2$$

(Eq. 5 is written in single-linear-layer form, but the text and Algorithm 1 use the block output: `loss = mse(y_q, y_f)` with `y = m_w(x)` for a whole block `m`.)

SignSGD update (Eq. 6, p. 4):

$$\theta_{t+1} = \theta_t - lr_t\cdot \mathrm{sign}(g_t)$$

Key step, the reachable range (p. 4). With linearly decaying lr from $lr_0=5\times10^{-3}$ over $T=200$ steps, each parameter moves by exactly $lr_t$ per step, so the maximum total displacement is

$$\sum_{t=0}^{T-1} lr_t \approx \frac{T\cdot lr_0}{2} = \frac{200\times 0.005}{2} = 0.5 .$$

Hence $V$ initialised at 0 can reach exactly $[-0.5, 0.5]$ (enough to flip any rounding decision one step up or down, no more), and $\alpha,\beta$ initialised at 1 and clipped at $\le 1$ cover $[0.5, 1.0]$. The lr schedule and step count are therefore coupled: $lr_0 = 1/T$ is the natural choice (and the "Ours*" search uses weight-clip lr of `1.0/steps` or `2.0/steps`, p. 7).

Four stated motivations for SignSGD (p. 4): (1) the optimum for up/down rounding is a region, only the threshold crossing matters, so gradient magnitude is not needed; (2) bounded solution space makes fixed-size steps efficient, whereas Adam "may struggle due to significant variations in gradient magnitude"; (3) step size is easy to reason about; (4) lighter in memory/compute than Adam.

Not stated in the PDF: how the gradient passes through $\lfloor\cdot\rceil$ (presumably STE) [FROM MEMORY: auto-round uses a straight-through estimator]. No regulariser pushing $V$ toward a binary value (contrast AdaRound) is used; $V$ stays continuous and the final rounding is just Eq. 3.

## Algorithm (Algorithm 1, p. 4)

```
Input: calibration data D, lr, total steps T, model M, block m_w with weights w, batch size bs
Output: best_V, best_alpha, best_beta
V <- 0; alpha <- 1.0; beta <- 1.0; best_l <- +inf
for i in 0..T:
    d   <- draw bs samples from D
    x   <- M(d)_m                 # inputs of block m
    y_f <- m_w(x)                 # FP block output
    w~  <- qdq(w, alpha, beta, V) # Eq. 3 with Eq. 4 scale
    y_q <- m_{w~}(x)              # quantized block output
    loss <- mse(y_q, y_f)         # Eq. 5
    loss.backward()
    if loss < best_l:
        best_V, best_alpha, best_beta <- V, alpha, beta
        best_l <- loss
    update alpha, beta, V with SignSGD
```

Notes: blocks are processed sequentially; the kept parameters are those with the lowest mini-batch loss seen (best-of-run selection on a batch of 8, a noisy criterion). Loss is evaluated before the update, so the final update is never used.

## Experimental setup (Section 4.1, pp. 5-6)

- Models: LLaMA-V1 7B/13B/30B/65B, LLaMA-V2 7B/13B/70B, Mistral-7B-v0.1. Generalisation: Gemma-2b, Llama-2-7b-chat, Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2, Mixtral-8x7B (+Instruct), Phi-3-mini-4k-instruct.
- Quantized: linear layers inside transformer blocks; embeddings and lm-head excluded. Asymmetric quantization. Configs W4G-1 (per-channel), W4G128, W3G128, W2G128 (G = group size).
- Primary metric: average zero-shot accuracy over 11 tasks (HellaSwag, WinoGrande, PIQA, LAMBADA, TruthfulQA, OpenBookQA, BoolQ, RTE, ARC-Easy, ARC-Challenge, MMLU) via lm-eval-harness. PPL on Wikitext2/PTB/C4 (GPTQ code) and Wikitext (lm-eval) is secondary.
- Baselines: RTN, GPTQ (act-order, true-sequential, static_group on), AWQ, HQQ, OmniQuant (official settings, 20 epochs incl. W2G128, LET disabled). "GPTQ+" = seed or preprocessing changed to work around non-positive-definite Hessian.
- SignRound defaults: 200 steps per block, lr 5e-3, batch size 8, linear lr decay, AMP.

## Calibration setup and sensitivity

- Dataset: `NeelNanda/pile-10k` (first 10k samples of The Pile), chosen "to mitigate overfitting on the WikiText and C4 datasets" (p. 6).
- 512 samples, same seed, sequence length 2048, "for all the methods that need calibration"; then the same sentence says "for other methods, we adhere to their official settings" (ambiguous which settings were overridden).
- OmniQuant: tried 512, 128, and 512 with batch size 4; "512 typically results in comparable or slightly higher performance for models <= 13B". For 70B, OmniQuant used 128 samples because of NaN loss and cost (p. 6; Table 8 caption p. 12).
- **Table 6 (p. 8), sensitivity at W4G-1 only, average accuracy:**

| Model | Seqlen_512 | Samples_128 | Batch_4 | Steps_100 | Steps_1000 | LR_1e-2 | Default |
|---|---|---|---|---|---|---|---|
| Mistral-7B | 60.32 | 61.82 | 61.78 | 61.06 | 62.58 | 61.27 | 62.33 |
| V2-7B | 57.91 | 56.41 | 57.21 | 57.10 | 57.19 | 55.89 | 57.48 |
| V2-13B | 60.88 | 60.87 | 61.21 | 60.80 | 61.01 | 61.03 | 61.20 |

  Reading: 512 -> 128 samples costs 0.33 to 1.07 points; seqlen 2048 -> 512 costs 2.01 on Mistral but gains 0.43 on V2-7B; 1000 steps is not monotonically better (V2-7B and V2-13B slightly worse than 200). Effects are non-monotone and of the same size as the method-to-method gaps at 4 bits. No seeds/variance are reported anywhere, and there is **no calibration-sensitivity study at 2 or 3 bits** and none on calibration-set domain.

## Main results

**Table 1 (p. 5), average accuracy over 11 tasks:**

| Config | Method | Mistral-7B | V2-7B | V2-13B | V2-70B |
|---|---|---|---|---|---|
| 16 bits | | 63.30 | 57.98 | 61.42 | 66.12 |
| W4G-1 | RTN | 58.84 | 55.49 | 60.46 | 65.22 |
| | GPTQ | 61.37 | 56.76 | 59.79 | 65.75 |
| | AWQ | 61.36 | 57.25 | 60.58 | 66.28 |
| | HQQ | 58.40 | 46.05 | 46.82 | 57.47 |
| | Omni | 60.52 | 56.62 | 60.31 | 65.80 |
| | Ours | 62.33 | 57.48 | 61.20 | 66.27 |
| | Ours* | 62.64 | 57.52 | 61.23 | 66.27 |
| W4G128 | RTN | 62.36 | 56.92 | 60.65 | 65.87 |
| | GPTQ | 62.32 | 56.85 | 61.00 | 66.22 |
| | AWQ | 62.16 | 57.35 | 60.91 | 66.23 |
| | HQQ | 62.75 | 57.41 | 60.65 | 66.06 |
| | Omni | 62.18 | 57.30 | 60.51 | 66.02 |
| | Ours | 62.62 | 57.57 | 60.85 | 66.39 |
| | Ours* | 62.87 | 57.97 | 60.90 | 66.41 |
| W3G128 | RTN | 58.20 | 53.81 | 58.57 | 64.08 |
| | GPTQ | 59.91 | 54.14 | 59.58 | 65.08 |
| | AWQ | 59.96 | 55.21 | 58.86 | 65.12 |
| | HQQ | 59.33 | 54.31 | 58.10 | 64.80 |
| | Omni | 58.53 | 54.72 | 59.18 | 65.12 |
| | Ours | 60.43 | 56.68 | 59.44 | 65.31 |
| | Ours* | 60.96 | 56.68 | 59.78 | 65.59 |
| W2G128 | RTN | 30.52 | 29.94 | 33.51 | 38.14 |
| | GPTQ | 39.61 | 35.37 | 42.46 | 28.47 |
| | AWQ | 30.06 | 30.10 | 32.16 | 32.23 |
| | HQQ | 31.41 | 29.87 | 35.28 | 37.42 |
| | Omni | 32.17 | 40.74 | 46.55 | 51.31 |
| | Ours | 52.71 | 48.64 | 53.46 | 61.69 |
| | Ours* | 53.01 | 50.34 | 54.16 | 61.77 |

"Ours*" = best of 8 hyperparameter choices: steps {200, 1000} x weight-clip lr {1.0/steps, 2.0/steps} x quantized-input {on, off} (p. 7). For 70B "only a few options" were tested (Table 1 caption). Ours* is selected on the evaluation metric, so it is an upper bound, not a fair entry.

Win counts on average accuracy across V1/V2/Mistral and the four configs (p. 7): vs GPTQ 30/32, vs AWQ 27/32, vs HQQ 15/16 (HQQ not run on V1), vs OmniQuant 29/32.

Headline "6.91% to 33.22% at 2 bits" (abstract; p. 7 attributes it to Table 2). My check: these two endpoints come from Table 1 W2G128, not Table 2: 53.46 - 46.55 = 6.91 (V2-13B vs OmniQuant, the best competitor) and 61.69 - 28.47 = 33.22 (V2-70B vs GPTQ, the worst competitor). So the range mixes "vs best baseline" at the low end with "vs worst baseline" at the high end.

### How 2, 3 and 4 bits differ

- **4 bits (W4G128):** everything, including RTN, is within about 1 point of FP16; method ordering is essentially noise. SignRound loses to HQQ on Mistral-7B (62.62 vs 62.75) and to GPTQ and AWQ on V2-13B (60.85 vs 61.00 / 60.91) (Table 1). On LLaMA-V1 (Table 11, p. 14) it loses on V1-30B (63.20 vs Omni 63.75, AWQ 63.35) and on V1-65B, where RTN (65.26) beats every calibrated method including Ours (65.08) and FP16 (65.15).
- **4 bits per-channel (W4G-1):** larger separation. RTN drops 4.46 on Mistral; SignRound is best on Mistral/V2-7B/V2-13B and ties AWQ on 70B (66.27 vs 66.28). HQQ collapses on V2-7B/13B/70B (46.05 / 46.82 / 57.47). GPTQ is below RTN on V2-13B (59.79 vs 60.46). Table 10 (p. 13): V1-65B Ours 64.74 vs Omni 64.86.
- **3 bits (W3G128):** gaps of 0.2 to 1.5 points; SignRound best in 3 of 4 Table 1 columns, loses to GPTQ on V2-13B (59.44 vs 59.58). Table 12 (p. 15): loses to AWQ on V1-7B (54.54 vs 54.96). Per-task oddity: V1-7B Ours MMLU 25.85 vs RTN 28.00.
- **2 bits (W2G128):** regime change. RTN/AWQ/HQQ are at chance (LAMBADA 0.00-0.85 on Mistral, Table 2 p. 5). GPTQ is partially functional but collapses on V2-70B (28.47; TruthfulQA 0.00 and LAMBADA 0.00, Table 13 p. 16; PPL NAN, Table 14). OmniQuant is weak on Mistral (32.17) but reasonable on LLaMA. SignRound retains 48.6 to 61.7 but is still 4.4 to 10.6 points below FP16. **One loss:** V1-7B Ours 41.80 vs Omni 43.68 (Table 13), with Ours LAMBADA 13.53 vs Omni 44.23.
- Larger models tolerate 2 bits better: gap to FP16 is 10.59 (Mistral-7B), 9.34 (V2-7B), 7.96 (V2-13B), 4.43 (V2-70B) from Table 1; V1: 15.21 (7B), 8.01 (13B), 7.12 (30B), 5.28 (65B) from Table 13.

### Rounding-method comparison (Table 3, p. 6)

| Config | Method | Steps | Mistral-7B | V2-7B | V2-13B |
|---|---|---|---|---|---|
| W4G-1 | FlexRound | 200 | 58.93 | 56.10 | 60.06 |
| | | 1000 | 60.62 | 56.98 | 60.29 |
| | | 5000 | 60.94 | 57.49 | 60.69 |
| | AdaRound | 200 | 58.30 | 55.06 | 59.86 |
| | | 1000 | 58.38 | 55.05 | 59.92 |
| | Ours | 200 | 62.33 | 57.48 | 61.20 |
| W2G128 | FlexRound | 200 | 30.10 | 30.01 | 30.66 |
| | | 1000 | 30.16 | 31.26 | 32.29 |
| | AdaRound | 200 | 30.74 | 30.21 | 30.36 |
| | | 1000 | 30.84 | 30.30 | 30.02 |
| | Ours | 200 | 52.71 | 48.64 | 53.46 |

AdaRound and FlexRound are at RTN/chance level at 2 bits. Caveats (p. 7): no official LLM implementations; unofficial ones used (an OpenReview FlexRound link and AIMET), no AMP; lr 2e-4 (7B models) and 1e-4 (13B). The text says SignRound in 200 steps beats "the 5000 steps required by other rounding methods", but 5000-step rows exist only for FlexRound at W4G-1; AdaRound stops at 1000 and W2G128 has no 5000-step row. FlexRound-5000 on V2-7B (57.49) actually edges Ours-200 (57.48).

### Ablations

**SignSGD vs Adam (Table 4, p. 7).** Adam lr swept over 2.5e-3 ... 2e-2 (8 values), 200 steps.
- W4G-1: best Adam vs SignSGD: Mistral 61.82 vs 62.33; V2-7B 57.45 vs 57.48; V2-13B 61.06 vs 61.20. Marginal.
- W2G128: best Adam vs SignSGD: Mistral 43.55 vs 52.71; V2-7B 45.15 vs 48.64; V2-13B 51.94 vs 53.46. Adam is also unstable in lr at 2 bits (V2-13B: 51.94 at 1.5e-2, 38.28 at 1.75e-2, 34.67 at 2e-2).
- So the optimizer choice matters mainly at 2 bits. Adam was not given more steps or a schedule search; whether it had lr decay is not stated.

**Rounding vs clipping (Table 5, p. 7).**

| | Mistral W4G-1 | V2-7B W4G-1 | V2-13B W4G-1 | Mistral W2G128 | V2-7B W2G128 | V2-13B W2G128 |
|---|---|---|---|---|---|---|
| RTN | 58.84 | 55.49 | 60.46 | 30.52 | 29.94 | 33.51 |
| Weight clip only | 61.10 | 57.41 | 60.10 | 46.60 | 40.53 | 49.77 |
| Rounding only | 61.62 | 56.74 | 60.64 | 52.32 | 49.14 | 54.41 |
| Default (both) | 62.33 | 57.48 | 61.20 | 52.71 | 48.64 | 53.46 |

Rounding carries most of the 2-bit gain. **Adding clip tuning hurts at W2G128 on V2-7B (-0.50) and V2-13B (-0.95)**; the authors acknowledge this (p. 8). Clip-only is below RTN on V2-13B W4G-1 (60.10 vs 60.46). Learned clipping alone already lifts 2-bit from chance to 40-50, which is far more than AWQ's or OmniQuant's clipping achieve in Table 1 on Mistral.

**Generalisation (Table 7, p. 8; detail Table 15, p. 19).** W4G128, 1000 steps, per-model hyperparameter choice: Gemma-2b 53.69 -> 53.40 (-0.54%); Llama-2-7b-chat 59.01 -> 58.97 (-0.07%); Llama-3-8B-Instruct 63.52 -> 63.12 (-0.63%); Mistral-7B-Instruct-v0.2 66.47 -> 66.21 (-0.39%); Mixtral-8x7B 66.98 -> 66.33 (-0.97%); Mixtral-8x7B-Instruct 70.00 -> 69.77 (-0.33%); Phi-3-mini-4k 66.62 -> 66.33 (-0.44%). "Variation %" is relative. These runs used lm-eval 0.4.0+ and real quantized models, so are not comparable to Tables 1-6 (p. 8). No baselines and no 2/3-bit results for these models.

## Cross-layer / cross-block error interaction and propagation

- Optimisation is block-wise output reconstruction (BRECQ-style), so intra-block cross-layer interaction is captured by the loss; no analysis of it is given.
- The only cross-block lever is the "quantized inputs" option: whether a block's calibration input is "the output from the previous quantized block or the previous original block" (p. 7). It appears only as one of the 8 Ours* choices; **there is no isolated ablation, no statement of which setting is the default in Table 1 "Ours", and no report of which setting won per model/bit-width.** Algorithm 1 line 4 (`x <- M(d)_m`) reads as inputs from the model `M` without saying whether earlier blocks are already quantized. [FROM MEMORY, unverified: the auto-round library exposes this as `enable_quanted_input`, default on.]
- No measurements of error accumulation with depth, no Hessian or sensitivity analysis. The target `y_f = m_w(x)` is the FP block applied to the same `x`, so if `x` comes from quantized predecessors the target is not the true FP activation; this mismatch is not discussed.
- Appendix B / Figure 2 (p. 17): distributions of V, alpha, beta per layer for Mistral-7B-v0.1 and Llama-2-7B at W4G-1 are "flat for most layers, except for a few layers at the beginning and the end" (p. 12). That is the only depth-dependent evidence; no numbers. A flat V distribution over [-0.5, 0.5] means many weights sit near the saturation bound of the reachable range.

## Compute cost

All on one NVIDIA A100 80GB, `low_gpu_mem_usage` disabled for SignRound (App. A, p. 12).

**Table 8 (p. 12), seconds at W4G-1:**

| Model | GPTQ | AWQ | HQQ | Omni | Ours |
|---|---|---|---|---|---|
| Llama-2-7B | 1821 | 1328 | 19 | 10255 | 1041 |
| Llama-2-13B | 3266 | 2630 | 30 | 18186 | 1918 |
| Llama-2-70B | 18517 | 13586 | 119 | 35694 | 9116 |

OmniQuant-70B used 128 samples; all others 512. 9116 s is the "approximately 2.5 hours" for 70B in the conclusion (p. 8). CPU and other resources were shared between processes, so timings are soft.

**Table 9 (p. 12), seconds at W4G-1, 200 steps:** FlexRound 9369 / 9628 / 17583; AdaRound 9332 / 9701 / 17865; Ours 1045 / 1041 / 1918 (Mistral-7B / Llama-2-7B / Llama-2-13B). The roughly 9x gap is attributed to the unofficial implementations lacking AMP "and other optimizations", so it is an implementation comparison, not an algorithmic one.

Memory footprint is not reported.

## Hidden assumptions and implementation tricks

- lr and steps are tied: lr0 = 1/T so the triangular schedule sums to 0.5. Table 6 "LR_1e-2" (sum = 1.0, allows V to overshoot) is worse on Mistral and V2-7B. The Ours* 1000-step option presumably rescales lr to 1/steps (stated only for the clip lr).
- alpha, beta clipped to <= 1 (p. 4); effective range [0.5, 1]. The clipping of V to [-0.5, 0.5] is implied by the reachable-range argument rather than stated as an explicit clamp.
- Best-loss checkpointing on a single mini-batch of 8 (Algorithm 1).
- AMP during tuning.
- Asymmetric quantization throughout; group size 128 for 2/3-bit. No symmetric results.
- The text twice says "linear weight decay" (p. 4, p. 7) where "linear learning rate decay" (p. 6) is evidently meant.
- GPTQ needed seed/preprocessing changes on some V1 models (GPTQ+), i.e. baseline numbers are partly hand-rescued.
- Calibration on pile-10k rather than WikiText2/C4, so baseline numbers are not comparable with those in the original GPTQ/AWQ/OmniQuant papers.

## Findings buried in the appendices

**Table 14 (p. 18), perplexity. SignRound's PPL can be bad or undefined even where accuracy is best.** (Column order Wiki2 / PTB / C4 / Wikitext-lm-eval; read from flattened text.)

- LLaMA-V2-7B, W4G-1: Ours 7.85 / 3005.52 / 7.71 / 10.34 versus RTN 6.12 / 82.85 / 8.16 / 10.06 and AWQ 5.81 / 57.09 / 7.70 / 9.42. SignRound is worse than RTN on Wikitext2 at 4 bits.
- LLaMA-V2-7B, W4G128: Ours 8.96 / 473.78 / 7.50 / 9.01 versus RTN 5.72 / 65.35 / 7.58 / 9.22.
- LLaMA-V2-7B, W3G128: Ours 8.09 / 164.90 / 8.12 / 9.76 versus AWQ 6.24 / 66.57 / 8.27 / 10.18.
- LLaMA-V2-7B, W2G128: Ours NAN on all four, although its accuracy is 48.64 (best). GPTQ gives 25.56 / 9429 / 34.87 / 79.65.
- LLaMA-V2-70B, W2G128: Ours NAN on all four (accuracy 61.69); GPTQ also NAN.
- LLaMA-V2-13B, W2G128: Ours 7.64 / 4250 / 11.73 / 57.52; GPTQ 11.30 / 410.9 / 15.11 / 270.6.
- Mistral-7B, W2G128: Ours 8.70 / 86.08 / 12.54 versus GPTQ 16.59 / 269.2 / 22.38 (Wikitext column OOM for all Mistral rows).
- LLaMA-V1-7B, W2G128: Ours 641.8 / 824.9 / 2533 / 1876 versus GPTQ 28.52 / 638.3 / 37.85 / 128.0. This matches the accuracy loss to OmniQuant on the same model (Table 13).
- LLaMA-V1-13B: Ours lm-eval Wikitext 113.24 (W4G-1) and 59.09 (W4G128) against FP16 14.06, while Wiki2/C4 are fine (5.21 / 6.93).
- LLaMA-V1-65B, W2G128: Ours 5.52 / NAN / NAN / 9.25.
- GPTQ has its own blow-ups: V2-7B PTB 1246 (W4G-1) and 2245 (W3G128); V2-13B Wikitext 942.3 (W4G-1), 334.2 (W3G128).
- AWQ PPL at W2G128 is 1e4 to 1e7 everywhere. OmniQuant and HQQ PPL are not reported in Table 14.

The authors' position (p. 6): PPL is dominated by outlier tokens, so accuracy is the primary metric. App. C: SignRound has the best PPL in "83 out of 124 scenarios" and "several quantization algorithms, including SignRound, exhibit sensitivity across different models and tasks". The V2-7B rows suggest a real failure mode (isolated very-low-probability tokens, or an fp16/AMP overflow) rather than mere metric noise, but the paper does not diagnose it.

Other appendix points: per-task Tables 10-13 show the 2-bit gains concentrate in LAMBADA, BoolQ, ARC-e, PIQA; TruthfulQA and RTE barely move from chance-like values, so the 11-task mean partly averages over near-constant tasks.

## Contradictions with other work stated by the paper

- Against AdaRound: second-order Taylor/QUBO approximation "may not yield accurate results" because the scaled rounding change makes other terms non-negligible (p. 2, p. 3).
- Against FlexRound: "not easily scalable to apply to LLMs" because it needs model- and task-specific hyperparameters (p. 3).
- Against AWQ/SmoothQuant-style equivalent transformations: depend on architecture for fusing the transformation (p. 2).
- Against PPL as the standard LLM-PTQ metric (p. 6), which is the main metric in GPTQ/AWQ/OmniQuant.
- Empirically: at W2G128 AWQ is at chance on all models and OmniQuant gives 32.17 on Mistral-7B (Table 1); GPTQ is below RTN on V2-13B at W4G-1 and on V2-70B at W2G128. These are weaker baseline numbers than the baselines' own papers report, under a different calibration set and with OmniQuant's LET disabled.

## Internal inconsistencies

- Section 4.5 says the generalisation runs chose "among 4 choices detailed in Section 4.1"; the choices are described in Section 4.2 and number 8 (4 if steps is fixed at 1000).
- The 6.91%-33.22% range is attributed to Table 2 (Mistral only) but derives from Table 1.
- Eq. 5 is layer-wise in form; the method is block-wise.
- Table 9 caption says 200 steps; the surrounding text talks about the slowness of the official 5000-step setting.
- Table 3 caption/table header labels the first column "Model" where it holds the config.

## Limitations and open questions

- Authors' own limitation (p. 9): a "noticeable gap" remains at 2 bits; they point to non-uniform and mixed-precision quantization as future work.
- No variance/seed study, with 4-bit differences well inside plausible noise.
- No theory for why SignSGD helps beyond the bounded-range argument; the Balles et al. condition (diagonally concentrated Hessian, max eigenvalue much larger than mean) is cited in related work (p. 3) but never checked for this objective.
- Why does clip tuning hurt when combined with rounding at 2 bits (Table 5)? Interaction between alpha/beta changing `s` and V being defined in units of `s` is a plausible cause; untested.
- Why is V2-7B PPL broken at all bit-widths while accuracy is fine? Why NAN PPL at 2 bits?
- Effect of quantized-input vs FP-input (cross-block error propagation) is never isolated.
- Calibration sensitivity is only tested at W4G-1; no domain-shift test; no 2/3-bit sensitivity.
- Weight-only; no activation quantization; no symmetric quantizers; no inference-speed numbers.
- "Ours*" selects hyperparameters on the test metric.
