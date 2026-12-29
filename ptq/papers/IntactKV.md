# IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact

- **PDF**: `ptq/inbox/pdf/IntactKV.pdf` (read via page-marked text `ptq/inbox/text/IntactKV.txt`)
- **Title on page 1**: "IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact" - matches the filename.
- **Authors (p.1)**: Ruikang Liu (1), Haoli Bai (2), Haokun Lin (3), Yuening Li (4), Han Gao (2), Zhengzhuo Xu (1), Lu Hou (2), Jun Yao (2), Chun Yuan (1, corresponding).
- **Affiliations (p.1)**: (1) Shenzhen International Graduate School, Tsinghua University; (2) Huawei Noah's Ark Lab; (3) Institute of Automation, Chinese Academy of Sciences; (4) The Chinese University of Hong Kong.
- **arXiv id / date as printed (p.1)**: arXiv:2403.01241v2 [cs.CL], 25 May 2024.
- **Venue**: not printed in the PDF text. [FROM MEMORY] Findings of ACL 2024.
- **Code (p.1)**: https://github.com/ruikangliu/IntactKV

## Read coverage

- 26 pages total; all 26 read in the extracted text.
- Main text pp.1-9 (Sections 1-7 incl. Limitations and Ethics), references pp.10-11, appendices A-J pp.12-18, appendix figures 6-21 pp.19-26.
- Not inspected: the figures themselves (Figs 1, 2, 4, 6-21 are images; only captions, axis ticks and legends survived extraction). Anything below about figure *shape* comes from the authors' captions and prose, not from me reading the plots. Tables extracted as one cell per line; I mapped cells to columns by header order and cross-checked duplicated tables (Table 3 vs Table 10, Table 4 vs Table 12, Table 6 vs Table 16) - they agree.

## Core problem

Existing outlier-handling in LLM PTQ (mixed precision, per-channel rescaling as in AWQ/SmoothQuant) assumes outliers live in fixed channels across all tokens. The paper reports a second kind: token-specific outliers at [BOS] and a few early uninformative tokens ("pivot tokens"), with magnitudes "over 1e3" and "hundreds of times larger" than channel-wise outliers (Sec 2.2, p.3; Fig 1, p.2). These tokens are the attention sinks; every later token attends to them, so quantization error in their keys/values contaminates all subsequent decoding steps. Examples given: [BOS] always; 28th token "'" in LLaMA-30B; 13th token "." in LLaMA-2-7B (Fig 1 caption, p.2). Concurrent work cited: Sun et al. 2024, "Massive activations" (p.3).

Fix: compute the KV cache of the pivot-token prefix with the full-precision model, store it, and feed it to the quantized model as `past_key_values`. Optionally train that cached KV as parameters.

## Mathematics

**Quantizer (Eq. 1, p.2)**: $\hat w = Q_b(w) = s\cdot\Pi_{\Omega(b)}(w/s)$, $\Omega(b)=\{0,\dots,2^b-1\}$. Asymmetric, group size 128 (Sec 4.1, p.5).

**Calibration loss for trainable IntactKV (Eq. 2, p.4)**:
$$\mathcal L(\Theta)=\tfrac12\sum_{l=1}^{L}\lVert f_l(w,x)-f_l(\hat w,x;\Theta)\rVert_2^2$$
$\Theta$ = the IntactKV tensors (prefix K and V for all layers), $f_l$ = output of Transformer layer $l$. Sum over all layers of full-model outputs (end-to-end forward of the quantized model, not block-wise reconstruction with FP inputs). Only $\Theta$ is trained; weights stay frozen.

**Attention head (Eq. 3, p.5)**: $h=\mathrm{softmax}(qK^\top/\sqrt d)\,V W^O$, with $K,V\in\mathbb R^{n\times d}$, $q\in\mathbb R^d$.

**Theorem 1 (p.5)**:
$$\lVert\Delta h\rVert_2\le C_1\lVert\Delta K\rVert_{2,\infty}\lVert\Delta V\rVert_F+C_2\lVert\Delta K\rVert_{2,\infty}+C_3\lVert\Delta V\rVert_F$$
$C_1=\frac{n^{3/2}}{\sqrt d}C_3\lVert q\rVert_2$, $C_2=C_1\lVert V\rVert_2$, $C_3=\lVert W^O\rVert_2$.

**Derivation (Appendix A, p.12)**. Let $s=\mathrm{softmax}(qK^\top/\sqrt d)$.

1. $\Delta h=[(s+\Delta s)(V+\Delta V)-sV]W^O=[\Delta s\,(V+\Delta V)+s\,\Delta V]W^O$, so
   $\lVert\Delta h\rVert_2\le(\lVert\Delta s\rVert_2(\lVert V\rVert_2+\lVert\Delta V\rVert_F)+\lVert\Delta V\rVert_F)\lVert W^O\rVert_2$, using $\lVert s\rVert_2\le\lVert s\rVert_1=1$ and $\lVert\cdot\rVert_2\le\lVert\cdot\rVert_F$.
2. Softmax relative condition number (Blanchard et al. 2021): $\frac{\lVert\mathrm{softmax}(x+\Delta x)-\mathrm{softmax}(x)\rVert_\infty}{\lVert\mathrm{softmax}(x)\rVert_\infty}\le\kappa(x)\frac{\lVert\Delta x\rVert_\infty}{\lVert x\rVert_\infty}$ with $\kappa(x)=n\lVert x\rVert_\infty$. With $x=qK^\top/\sqrt d$, $\Delta x=q\Delta K^\top/\sqrt d$: $\lVert\Delta s\rVert_\infty\le n\lVert\Delta x\rVert_\infty\le\frac{n}{\sqrt d}\lVert q\rVert_2\lVert\Delta K\rVert_{2,\infty}$ (Cauchy-Schwarz row-wise, $\lVert s\rVert_\infty\le1$).
3. $\lVert\Delta s\rVert_2\le\sqrt n\lVert\Delta s\rVert_\infty\le\frac{n^{3/2}}{\sqrt d}\lVert q\rVert_2\lVert\Delta K\rVert_{2,\infty}$. Substituting into step 1 gives the theorem.

**How IntactKV enters (p.5)**: split rows into pivot $p$ and rest. $\lVert\Delta K\rVert_{2,\infty}=\max(\lVert\Delta K_p\rVert_{2,\infty},\lVert\Delta K_{\setminus p}\rVert_{2,\infty})$, $\lVert\Delta V\rVert_F=\sqrt{\lVert\Delta V_p\rVert_F^2+\lVert\Delta V_{\setminus p}\rVert_F^2}$. IntactKV sets $\Delta K_p=\Delta V_p=0$.

**Reader's comments on the theory (mine, not in the PDF)**:
- The printed proof writes $n^{2/3}$ in the last display (p.12) while the theorem says $n^{3/2}$ (p.5); $\sqrt n\cdot n=n^{3/2}$, so the proof line is a typo. The main text also points to "Appendix 7" for the proof; it is Appendix A.
- The K term is a max over rows, so zeroing the pivot rows lowers the bound only if a pivot row was the argmax. The V term always shrinks. The paper says the bound "decreases" without this qualification.
- $q$ is treated as unperturbed, although in a quantized model the query is also perturbed. The condition-number inequality is a first-order statement used as a hard bound.
- The bound grows as $n^{3/2}$ and is single-head, single-layer; "readily extended to the FFN module and multiple layers" (p.5) is asserted, not shown. It is an upper bound only and says nothing about why pivot rows matter more than other rows; that argument is empirical (Fig 2).

## Algorithm

Inference (Fig 3b, p.4):
```
intactkv = fp16_model(input=prompt).past_key_values   # prompt = [BOS] or system prompt
del fp16_model
for query in queries:
    output = quantized_model(input=query[len(prompt):], past_key_values=intactkv)
```

Variants (Sec 3.1 p.4, Sec 4.1 p.5):
- **IntactKV[B]**: prefix = [BOS] only (size 1). Used for pretrained LLMs and for PPL / MMLU / commonsense QA.
- **IntactKV[P]**: prefix = full system prompt (Vicuna: 34 tokens, App. B p.12, C.1 p.12). Used for MT-Bench.
- Constraint: prefix must start at token 0 and be contiguous so it is input-agnostic and the FP model can be discarded (p.4). So one cannot cherry-pick the highest-MSE-reduction positions.

Calibration ("+Cal", Sec 3.2 p.4-5, Sec 4.1 p.6):
```
Theta <- FP-generated KV of prefix
for 160 optimizer steps (grad accumulation 16; = 20 epochs over 128 samples):
    loss = 1/2 * sum_l || f_l(w, x) - f_l(w_hat, x; Theta) ||^2   # computed on ChatGPT-response tokens only
    AdamW(lr = 2e-4) update on Theta only
```

## Calibration setup

| Component | Data | Samples | Seq length | Source |
|---|---|---|---|---|
| IntactKV training | ShareGPT (Aeala/ShareGPT_Vicuna_unfiltered), multi-turn | 128 random | not stated | Sec 4.1 p.6 |
| GPTQ baseline | C4, AutoGPTQ, `--desc_act` on | not stated | not stated | Sec 4.1 p.5, App. E p.13 |
| AWQ baseline | Pile; official released params for LLaMA, re-run for Vicuna | not stated | not stated | App. E p.13 |
| OmniQuant weight-only | WikiText2, `--lwc` only | not stated | not stated | App. E p.13 |
| OmniQuant W+A | official checkpoints reused (LLaMA, LLaMA-2) | - | - | App. E p.13 |
| QuaRot W+A | WikiText2, official code | not stated | not stated | App. E p.13 |
| Fig 2 MSE study | ShareGPT validation, 128 sequences, common 34-token prefix, RTN 3-bit g128 | 128 | not stated | App. D p.12-13 |
| Fig 1 / Figs 6-21 | ShareGPT, one random sequence of length 128, first 64 tokens plotted, attention mean-pooled over heads | 1 | 128 | App. C.1 p.12 |

**Calibration-sensitivity evidence: none.** No ablation over calibration dataset, sample count, sequence length, seeds or epochs for IntactKV training. The only sensitivity-type comparison is trainable-parameter choice (Table 14, below). Note the confound: the four baselines are each calibrated on a different corpus (C4 / Pile / WikiText2), and PPL is evaluated on C4 and WikiText2, so cross-method rankings in Tables 1, 7, 8 mix method and calibration-set effects. The within-method "+IntactKV" deltas are not affected by this.

Related non-calibration variance control: MT-Bench generation run 3 times (seeds 42, 43, 44), mean reported; judged with gpt-4-0125-preview because GPT-4 scores varied even at temperature 0 (App. F p.14-15). No standard deviations are reported anywhere.

## Empirical numbers

### PPL, INT3-g128 weight-only, C4 (Table 1, p.6)

| Method | L-7B | L-13B | L-30B | L-65B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|---|---|---|
| FP16 | 7.36 | 6.82 | 6.15 | 5.83 | 7.28 | 6.75 | 5.73 |
| RTN | 9.15 | 7.89 | 6.85 | 6.33 | 8.97 | 7.60 | 6.27 |
| +IntactKV[B] | 8.52 | 7.66 | 6.69 | 6.20 | 8.61 | 7.48 | 6.13 |
| GPTQ | 8.59 | 7.49 | 6.73 | 6.29 | 9.58 | 7.43 | 6.33 |
| +IntactKV[B] | 8.30 | 7.42 | 6.62 | 6.23 | 9.27 | 7.36 | 6.28 |
| OmniQuant | 8.26 | 7.39 | 6.65 | 6.18 | 8.35 | 7.43 | 6.12 |
| +IntactKV[B] | 8.25 | 7.39 | 6.64 | 6.18 | 8.33 | 7.40 | 6.11 |
| AWQ | 8.26 | 7.38 | 6.59 | 6.16 | 8.31 | 7.32 | 6.05 |
| +IntactKV[B] | 8.12 | 7.36 | 6.54 | 6.12 | 8.18 | 7.29 | 6.04 |

### PPL, INT3-g128 weight-only, WikiText2 (Table 7, p.13)

| Method | L-7B | L-13B | L-30B | L-65B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|---|---|---|
| FP16 | 5.69 | 5.08 | 4.09 | 3.52 | 5.48 | 4.89 | 3.33 |
| RTN | 6.98 | 5.88 | 4.84 | 4.22 | 6.65 | 5.52 | 3.99 |
| +IntactKV[B] | 6.52 | 5.70 | 4.69 | 4.05 | 6.40 | 5.44 | 3.84 |
| GPTQ | 6.62 | 5.68 | 4.75 | 4.20 | 7.29 | 5.52 | 4.02 |
| +IntactKV[B] | 6.51 | 5.62 | 4.63 | 4.12 | 7.00 | 5.46 | 3.97 |
| OmniQuant | 6.20 | 5.46 | 4.59 | 3.95 | 6.10 | 5.32 | 3.81 |
| +IntactKV[B] | 6.18 | 5.46 | 4.58 | 3.95 | 6.10 | 5.31 | 3.80 |
| AWQ | 6.34 | 5.53 | 4.60 | 3.95 | 6.25 | 5.32 | 3.75 |
| +IntactKV[B] | 6.23 | 5.49 | 4.54 | 3.89 | 6.14 | 5.29 | 3.72 |

Pattern: gain is largest on RTN, moderate on GPTQ/AWQ, near zero on OmniQuant (0.00-0.03). For OmniQuant the LWC clipping parameters were retrained with IntactKV[B] in the loop (App. E p.13), so even co-adaptation yields almost nothing.

### LLaMA-3, INT3-g128 weight-only (Table 8, p.13)

| Method | L3-8B C4 | L3-8B Wiki2 | L3-70B C4 | L3-70B Wiki2 |
|---|---|---|---|---|
| FP16 | 9.48 | 6.15 | 7.20 | 2.87 |
| RTN | 18.96 | 12.05 | 18.65 | 8.01 |
| +IntactKV[B] | 16.89 | 10.77 | 14.11 | 5.43 |
| GPTQ | 51.69 | 26.14 | 5.1E4 | 5.1E4 |
| +IntactKV[B] | 13.08 | 8.32 | 3.5E4 | 4.5E4 |
| OmniQuant | 14.46 | 9.09 | 9.04 | 5.29 |
| +IntactKV[B] | 13.99 | 8.88 | 8.83 | 5.02 |
| AWQ | 12.69 | 8.15 | 8.55 | 4.66 |
| +IntactKV[B] | 12.42 | 7.97 | 8.35 | 4.41 |

GPTQ on LLaMA-3-8B goes 51.69 -> 13.08 (C4) with a single FP [BOS] KV: the largest effect in the paper and unexplained. GPTQ on LLaMA-3-70B is collapsed (5.1E4) with or without IntactKV; the paper does not comment on either.

### OPT / Mistral, INT3-g128 (Table 9, p.13)

OPT-6.7B: FP16 12.75/10.83, RTN 36.18/23.91, AWQ 13.39/11.38, AWQ+IntactKV[B] 13.37/11.32 (C4/Wiki2). Mistral-7B: FP16 8.39/5.30, RTN 9.65/6.20, AWQ 9.29/5.95, AWQ+IntactKV[B] 9.25/5.93. Gains of 0.02-0.06 PPL; RTN+IntactKV not reported here.

### Vicuna, INT3-g128, averages (Table 2, p.6)

MMLU 5-shot avg (v1.5-7B / v1.5-13B / v1.3-7B / v1.3-13B / v1.3-33B):
- FP16 49.84 / 55.78 / 47.12 / 52.10 / 59.30
- RTN 44.62 / 51.44 / 39.33 / 44.56 / 53.18; +IntactKV[B] 45.93 / 51.89 / 41.74 / 46.73 / 55.20
- GPTQ 43.99 / 52.95 / 40.12 / 47.83 / 55.84; +IntactKV[B] 44.86 / 52.49 / 41.55 / 48.53 / 56.32
- OmniQuant 46.62 / 52.82 / 42.95 / 48.23 / 55.21; +IntactKV[B] 46.27 / 52.67 / 43.85 / 48.31 / 55.51
- AWQ 46.45 / 52.92 / 43.08 / 48.56 / 56.09; +IntactKV[B] 46.87 / 53.58 / 44.67 / 49.05 / 56.91

Commonsense QA 0-shot avg (same model order):
- FP16 65.33 / 68.38 / 64.52 / 67.22 / 69.53
- RTN 61.36 / 66.12 / 59.05 / 63.43 / 67.33; +IntactKV[B] 61.94 / 65.91 / 61.26 / 63.94 / 67.95
- GPTQ 58.61 / 66.34 / 59.56 / 65.11 / 66.66; +IntactKV[B] 59.12 / 66.53 / 60.46 / 65.13 / 67.93
- OmniQuant 62.30 / 65.58 / 60.89 / 64.62 / 67.61; +IntactKV[B] 62.01 / 65.67 / 60.66 / 64.89 / 67.61
- AWQ 62.18 / 66.51 / 60.75 / 64.56 / 67.67; +IntactKV[B] 62.49 / 66.93 / 61.93 / 65.02 / 67.90

Regressions inside the paper's own table: GPTQ MMLU v1.5-13B (52.95 -> 52.49); OmniQuant MMLU v1.5-7B and v1.5-13B; RTN QA v1.5-13B (66.12 -> 65.91); OmniQuant QA v1.5-7B and v1.3-7B.

Per-category detail for Vicuna-v1.3-13B: Table 3 (p.7, MMLU 0/5-shot) and Table 4 (p.7, seven QA tasks at w3g128 and w4g128). Full per-model tables: Table 10 (INT3 MMLU, p.14), Table 11 (INT4 MMLU, p.15), Table 12 (INT3+INT4 QA, p.16). In Tables 10-12 only AWQ gets a "+IntactKV[B]" row.

### MT-Bench, GPT-4-Turbo judge, scale 10

INT3-g128 (Table 5, p.8), Vicuna-v1.5-7B / 13B:
- FP16 5.31 / 5.52
- RTN 4.34 / 5.13; +IntactKV[P] 4.72 / 5.27; +Cal 4.73 / 5.30
- OmniQuant 4.78 / 5.05; +IntactKV[P] 4.94 / 5.10; +Cal 4.85 / 5.24
- AWQ 4.74 / 5.17; +IntactKV[P] 4.68 / 5.34; +Cal 4.84 / 5.44

INT4-g128 (Table 13, p.17):
- FP16 5.31 / 5.52; RTN 5.18 / 5.47; OmniQuant 5.09 / 5.48
- AWQ 5.22 / 5.28; +IntactKV[P] 5.32 / 5.35; +Cal 5.36 / 5.50

Calibration-method comparison (Table 14, p.17; caption names no model, values match Vicuna-v1.5-13B): AWQ 5.17 / 5.28; +IntactKV[P] 5.34 / 5.35; +IntactKV[P]+gbias 5.31 / 5.47; +IntactKV[P]+Cal 5.44 / 5.50 (INT3 / INT4). "gbias" = tuning the per-group quantization bias (zero-point), same 128 samples, 20 epochs.

### KV-cache quantization (Fig 4, p.8; Sec 4.3 p.8-9)

Figure only; no table. Stated in prose: IntactKV kept FP16, rest of KV quantized (asymmetric per-head dynamic) to 3/4/8/16 bits on top of AWQ INT3/INT4 weights, MMLU 5-shot, four Vicuna models. For INT4 weights the average gain is 0.27%; INT8 KV is near-lossless; INT8 KV + IntactKV can beat plain AWQ with FP16 KV, mainly at INT3 weights. I did not read values off the plot.

### Weight + activation, INT4 (Table 6, p.9)

| Method | L-7B C4 / Wiki2 | L-13B | L2-7B | L2-13B | L3-8B |
|---|---|---|---|---|---|
| FP16 | 7.36 / 5.69 | 6.82 / 5.08 | 7.28 / 5.48 | 6.75 / 4.89 | 9.48 / 6.15 |
| OmniQuant | 17.03 / 12.17 | 15.65 / 11.16 | 21.40 / 14.74 | 16.24 / 12.28 | - |
| +IntactKV[B] | 16.24 / 11.32 | 13.87 / 10.04 | 20.01 / 13.70 | 15.91 / 11.00 | - |
| QuaRot | 8.23 / 6.29 | 7.40 / 5.55 | 8.30 / 6.11 | 7.51 / 5.39 | 13.42 / 8.21 |
| +IntactKV[B] | 8.05 / 6.15 | 7.32 / 5.45 | 8.12 / 5.97 | 7.25 / 5.21 | 12.23 / 7.54 |

Average PPL improvement 1.07 (OmniQuant) and 0.31 (QuaRot) (p.9). In the OmniQuant row IntactKV is itself RTN-quantized to 4 bits; in the QuaRot row it stays FP16 (App. E p.13-14).

Table 16 (p.18), OmniQuant W4A4 with IntactKV[B] at FP16 vs 4-bit: 16.26/11.30 vs 16.24/11.32 (L-7B), 13.89/10.00 vs 13.87/10.04 (L-13B), 19.97/13.61 vs 20.01/13.70 (L2-7B), 15.77/10.94 vs 15.91/11.00 (L2-13B). Average WikiText2 increase 0.05 (App. I p.17).

Table 15 (p.18), KV statistics on one 1024-token sequence, averaged over layers (AbsMax / Std):

| Model | Pivot K | Pivot V | Non-pivot K | Non-pivot V |
|---|---|---|---|---|
| LLaMA-7B | 3.15 / 0.38 | 0.63 / 0.04 | 13.91 / 1.58 | 2.34 / 0.46 |
| LLaMA-13B | 3.02 / 0.35 | 0.73 / 0.05 | 13.69 / 1.56 | 2.62 / 0.49 |
| LLaMA-2-7B | 2.76 / 0.30 | 0.79 / 0.05 | 14.28 / 1.65 | 2.23 / 0.42 |
| LLaMA-2-13B | 2.73 / 0.27 | 0.75 / 0.05 | 14.60 / 1.62 | 2.57 / 0.44 |
| LLaMA-3-8B | 3.30 / 0.37 | 0.57 / 0.03 | 15.86 / 2.19 | 1.54 / 0.27 |

## 2 / 3 / 4-bit differences

- **2-bit: no results at all.** The paper states it focuses on INT3 and INT4 (Sec 4.1, p.5).
- **3-bit (g128)**: where the method earns its keep. RTN C4 PPL improves 0.12-0.63 (Table 1); MMLU 5-shot RTN +0.45 to +2.41 points (Table 2); AWQ MMLU average +0.8 (p.8); commonsense QA average +0.45 across models and methods (p.8); LLaMA-3 gains are much larger (Table 8).
- **4-bit (g128)**: gains mostly within what looks like noise. AWQ+IntactKV vs AWQ on MMLU 5-shot: 48.95->49.14, 55.20->55.31, 46.52->46.43, 51.63->51.74, 58.65->58.70 (Table 11, p.15). QA avg: 64.88->65.12, 68.21->68.32, 63.48->63.86, 66.80->66.89, 68.87->68.72 (Table 12, p.16). Vicuna-v1.3-13B QA at w4: RTN 66.84->66.84, OmniQuant 66.56->66.46, GPTQ 66.62->66.86 (Table 4, p.7). The paper concedes "relatively less improvement" at INT4 (App. G.2, p.15-16). No 4-bit PPL table for weight-only.
- MT-Bench is the exception: INT4 AWQ+IntactKV[P]+Cal reaches 5.36 / 5.50 vs FP16 5.31 / 5.52 (Table 13).
- W4A4 is far harsher than W4-only, and there IntactKV helps again (Table 6).

## Cross-layer / error-propagation content

- The motivating mechanism is propagation across *tokens* through attention, not across layers: an error in pivot K/V is re-read by every later decoding step.
- Cross-layer: the FP prefix KV is supplied at every layer, so the prefix positions carry zero accumulated upstream error at all depths. This is the one place the method removes inter-layer accumulation entirely, but only for those positions.
- Fig 2 (p.2; details App. D p.12-13): MSE of the last Transformer layer output and summed MSE over all attention layers vs IntactKV size, RTN 3-bit g128, LLaMA-13B / 30B / LLaMA-2-7B / 2-70B, computed on tokens after the 34-token prefix. Authors' reading: MSE falls monotonically with size, with the sharpest drops when a pivot position enters the prefix (axis marks at 1; 1 and 28; 1 and 13; 1 and 28). Exact values not recoverable from the text extraction.
- Eq. 2 trains against the sum of all layers' output errors under a full quantized forward pass, so the trained prefix is compensating for accumulated downstream error ("compensate for the quantization error accumulated in the following tokens", p.4). No per-layer breakdown of what it compensates.
- No analysis of how error grows with depth, no layer-wise ablation (e.g. FP KV in a subset of layers), no interaction study with the base quantizer's layer-wise objective. Theorem 1 is single-layer.

## Compute cost

- IntactKV generation: one FP forward pass over the prefix; FP model then discarded.
- Inference: no added latency; prefill of the prefix is skipped (p.4).
- Memory: 34 system-prompt tokens for Vicuna-v1.5-7B = 0.13% of model parameters (p.4).
- Calibration: about 10 minutes for 7B, under 20 minutes for 13B "on one computing device" (p.5, p.8). Hardware not named.

## Hidden assumptions and implementation tricks

- **PPL protocol is modified**: the first token of each evaluation segment is replaced by [BOS] (App. F p.14). Baselines appear to be evaluated the same way, but numbers are not directly comparable with papers using the stock GPTQ loader.
- **[BOS] is prepended for commonsense QA** in lm-evaluation-harness (App. F p.14).
- **MMLU and QA on Vicuna are run without the Vicuna system prompt**, because wrapping MMLU prompts in it hurt accuracy (App. F p.14). So IntactKV[P] is evaluated only on MT-Bench; every accuracy table uses the size-1 variant.
- GPTQ run with `--desc_act` (App. E p.13).
- OmniQuant weight-only: IntactKV[B] is inserted into LWC training; W+A: not possible with LET, official checkpoints reused; LET incompatible with GQA so no OmniQuant on LLaMA-3 (App. E p.13).
- Under W+A with integer attention the prefix cannot stay FP16, so it is RTN-quantized; this works because pivot KV has small range (Table 15). QuaRot keeps it FP16 because QuaRot's attention is already mixed precision.
- Deployment assumption: the prefix must be fixed and known in advance. A different system prompt requires regenerating (and recalibrating) IntactKV from the FP model.
- Calibrated IntactKV[B] is "comparable" to uncalibrated (p.5, p.6); training only pays off with the longer [P] prefix. No numbers given for calibrated [B].
- "Lossless" refers to the prefix KV only; hidden states of later tokens are still produced by quantized weights.

## Findings buried in appendices

- Pivot-token positions are the same in Vicuna and the LLaMA of the same size, despite fine-tuning (App. C.3, p.12).
- Pivot tokens appear only at the very start of the sequence and [BOS] is always one (App. C.2, p.12); also reported for OPT-6.7B and Mistral-7B (App. C.4; Figs 20-21, p.26).
- Pivot-token K/V are much *smoother* than non-pivot K/V (Table 15): the massive activations are in the residual stream, not in the cached keys/values. This is why quantizing IntactKV itself costs about 0.05 PPL.
- GPT-4 judging is non-deterministic at temperature 0; switch to GPT-4-Turbo plus 3 seeds (App. F).
- Group-bias tuning is better than plain IntactKV[P] at INT4 (5.47 vs 5.35) but worse at INT3 (5.31 vs 5.34) (Table 14).

## Claims vs tables (my checks)

- "average improvement of 1.05% over OmniQuant and 0.8% over AWQ" (p.8): 0.8 is AWQ+IntactKV vs AWQ. 1.05 is **AWQ+IntactKV vs OmniQuant** (I recomputed from Table 2: 0.25, 0.76, 1.72, 0.82, 1.70 -> 1.05). OmniQuant+IntactKV vs OmniQuant averages about 0.16 from the same table.
- "consistent improvement" (abstract): several regressions listed above; AWQ+IntactKV[P] without Cal lowers Vicuna-v1.5-7B MT-Bench at INT3 (4.74 -> 4.68, Table 5); OmniQuant +Cal is below no-Cal on 7B (4.85 vs 4.94).
- "all other methods clearly lag behind the full-precision model" at INT4 MT-Bench (p.8, p.17): on Vicuna-v1.5-13B, RTN 5.47 and OmniQuant 5.48 vs FP16 5.52 and AWQ+Cal 5.50 (Table 13). Plain AWQ (5.28) is the weakest INT4 baseline on 13B.
- "lossless INT4 ... for Vicuna-v1.3-13B on commonsense QA" (p.2): 66.89 vs FP16 67.22 (Table 4).
- With no variance reported, differences of 0.1-0.3 points are not interpretable.

## Contradictions with other work stated by the paper

- Against the premise of LLM.int8 / SmoothQuant / AWQ that outliers "persist in fixed channels across all tokens": "we find this is not the case for all outliers" (p.1, p.3).
- No other explicit disagreement. Sun et al. 2024 and Bondarenko et al. 2023 are cited as consistent.

## Limitations and open questions

Stated (Sec 6, p.9): evaluation coverage may be insufficient; the effect of long context on quantized models is unknown.

Not stated, from my reading:
- No 2-bit, no per-channel (non-grouped) setting, no symmetric quantization.
- No calibration-sensitivity study; no seeds or error bars; one calibration corpus (ShareGPT) evaluated on one benchmark (MT-Bench).
- Gain shrinks as the base quantizer improves (RTN > GPTQ/AWQ > OmniQuant); unclear what remains on top of methods that already protect the first token.
- The LLaMA-3 GPTQ result (51.69 -> 13.08) suggests the base GPTQ run was partly broken at the [BOS] position; whether IntactKV is repairing a calibration artifact (e.g. calibration segments lacking [BOS]) is not examined.
- Does the benefit persist over long generations, where the fixed prefix is a shrinking share of the context?
- Requires the FP model at setup time and a fixed prefix.
- IntactKV[P] calibration tunes 34 tokens x all layers of K and V on 128 chat samples and is scored on chat; overfitting to the chat distribution is not tested on PPL/MMLU.
