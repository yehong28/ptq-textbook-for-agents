# ZipCal — Frequency Matters: Fast Model-Agnostic Data Curation for Pruning and Quantization

- **PDF**: `ptq/inbox/pdf/ZipCal.pdf` (filename matches content: the method is named ZipCal)
- **Title (p.1)**: "Frequency Matters: Fast Model-Agnostic Data Curation for Pruning and Quantization"
- **Authors (p.1)**: Francesco Pio Monaco, Elia Cunegatti, Flavio Vella, Giovanni Iacca
- **Affiliation (p.1)**: University of Trento
- **arXiv id / date (p.1 margin stamp)**: arXiv:2603.16105v4 [cs.CL], 27 Aug 2026. No venue printed in the PDF.
- **Code (p.1 footnote)**: https://github.com/FrancescoMonaco/ZipCal
- **Read coverage**: all 24 pages read in full from pypdf text extraction (main text pp.1-9; Limitations/Ethics/Acknowledgments p.10; references pp.10-13; appendices A-E pp.14-24, including Tables A1-A12). Figures 1, 2, A1-A4 are plots: only captions, axis labels and the text describing them were readable; curve values were not extracted.

**Relevance to a PTQ chapter**: this is a calibration-*data-selection* paper, not a quantizer. Quantization is evaluated only with off-the-shelf GPTQ and AWQ at W4A16. It is useful as calibration-sensitivity evidence (domain, language, sample count, sequence length), with the data-quality caveats listed in section 12.

---

## 1. Core problem

Compression methods (pruning and PTQ) pick calibration data by uniform random sampling from C4/Pile/WikiText. Model-dependent curation (COLA, He et al. 2025; perplexity ranking, Marion et al. 2023) needs forward passes and gets expensive with model and corpus size. The paper asks for a selector that is (G1) scalable, (G2) model-agnostic, (G3) usable across single- and multi-domain corpora (p.2). Hypothesis (p.2, p.3 §3): random small samples over-represent the Zipfian head; a set maximising lexical diversity covers the tail and exposes "rare tokens and diverse semantic contexts that trigger critical activation outliers".

## 2. Mathematics

There is very little. No quantization-error analysis; the method is greedy maximum vocabulary coverage.

**Selection rule (Eq. 1, p.3).** After sanitisation (lower-casing tokens, removing special tokens such as EOS; p.10 Limitations also mentions "subword marker stripping"), with $V(s)$ the sanitised token set of sample $s$ and $V_{\text{covered}}$ the union over already selected samples:

$$s^* = \arg\max_{s \in P} \; |V(s) \setminus V_{\text{covered}}|$$

Tie-break: the sample with the most unique tokens (p.3). The text calls it a "randomized greedy selection heuristic", but Algorithm 1 has no randomisation step.

[FROM MEMORY] This is greedy maximum coverage over a monotone submodular set function $f(S)=|\bigcup_{s\in S} V(s)|$; the classic $(1-1/e)$ approximation guarantee applies. The paper does not state this.

**Lemma 3.1 (p.3): $O(nk)$.** Iteration $i$ evaluates $T_i = n-i+1$ candidates, so

$$T_{\text{tot}} = \sum_{i=1}^{k} (n-i+1) = kn - \frac{k(k+1)}{2} + k \quad\text{(Eq. 2)}$$

Each evaluation is a set difference bounded by the context window $w$, treated as a constant, giving $O(kn)$. (The printed proof writes $T_i = N-i+1$ with a capital $N$ and "$i \in (1,k)$".) Hidden constant: the real cost is $O(nkw)$, and $w=2048$ here.

**Lemma 3.2 (p.4; proof p.14 App. A): Multi-Domain is $O(mNk)$**, $N=\max_i n_i$. Stage 1: $m$ single-domain runs, $\le mkN$. Stage 2: greedy k-centers over a pool of $mk$ candidates costs $O(k\cdot mk\cdot d)$ with $d$ the embedding dimension; dropped as negligible since $m,k \ll N$. The embedding forward pass (all-MiniLM-L6-v2) is not counted.

**k-centers objective (Alg. 2 line 9, p.14):** $s^* = \arg\max_{s\in P\setminus S}\; \min_{z\in S} \text{dist}(s,z)$. The distance function is not specified.

**Compression objectives as stated (p.4):** Wanda score $|W_{ij}|\cdot\|X_j\|_2$; GPTQ minimises layer-wise $\|WX-\hat WX\|_2^2$; AWQ scales salient weights by activation magnitude $|X|$.

## 3. Algorithms (pseudocode)

**Algorithm 1 — ZipCal (p.3)**
```
Input: dataset D, number of samples k
S, V_covered <- {}
for s in D:  V_s <- { sanitize(t) : t in s, t not in SpecialTokens }
for i = 1..k:
    s* <- argmax_{s in D \ S} |V_s \ V_covered|     # ties: most unique tokens
    S <- S ∪ {s*};  V_covered <- V_covered ∪ V_{s*}
return S
```

**Algorithm 2 — Multi-Domain ZipCal (p.14)**
```
Input: datasets D_1..D_m, final budget k
P <- {}
for each D_i:  P <- P ∪ ZipCal(D_i, k)             # pool of m*k
embed every s in P with a lightweight encoder (all-MiniLM-L6-v2)
s_1 <- random s in P;  S <- {s_1}
for j = 2..k:
    s* <- argmax_{s in P \ S} min_{z in S} dist(s, z)
    S <- S ∪ {s*}
return S
```
Rationale for the hierarchy (p.3-4): running ZipCal on the concatenation lets one large or lexically dense corpus dominate.

## 4. Experimental setup (p.4-5)

- **Compression**: Wanda 25% unstructured sparsity; 2SSP 25% structured; GPTQ W4A16; AWQ W4A16. GPTQ/AWQ implementation and hyperparameters (group size, damping, block size, symmetric/asymmetric, per-channel) are **not stated anywhere**.
- **Models**: Llama-3.1-8B-Instruct, gemma-2-9b-it (downstream); Llama-3.1-8B, Gemma-2-9B base (perplexity); Qwen3-8B (Table A10, p.23); Llama-3.1-70B-Instruct (Tables A11-A12, p.24).
- **Calibration default**: context length $w=2048$, $k=128$ samples (p.4). Calibration source = the datasets of one functional category (LangMod, Math, CommQA, NLI, KnowTran), or all pooled for Multi-Domain. Many source items are far shorter than 2048 tokens (median 30 tokens for HellaSwag, 171 for BoolQ, p.8); how short items are padded or concatenated to $w$ is not stated.
- **Baselines**: uniform random; COLA (He et al. 2025); DSnoT as named by the paper, citing Ji et al. 2025 (App. E, p.18).
- **Evaluation**: LM-Evaluation-Harness; perplexity on WikiText, C4, Pile; GSM8k 5-shot, SVAMP, MMLU-M; WinoGrande, XWinograd, CommonsenseQA, HellaSwag, OpenBookQA, XCOPA; RTE, ANLI; MMLU-K/ES/ZH, XQuAD, XNLI, ARC, WMT14 (p.4-5). Languages EN, ES, ZH.
- **Seeds**: standard deviations "derived from 3 seeded runs" (p.14).
- **Compute**: about 1200 GPU hours for the two main models (p.4 footnote 2). No hardware listed.

## 5. Empirical numbers (exact, with references)

### 5.1 vs random — Table 2, p.5 (Llama-3.1-8B-Instruct; mean over 11 tasks)
| | Dense | Wanda 25% Rand / ZipCal | GPTQ W4A16 Rand / ZipCal | AWQ W4A16 Rand / ZipCal |
|---|---|---|---|---|
| Mean | 64.73 | 61.51 / 62.20 | 59.34 / 60.22 | 56.97 / 57.55 |
| ANLI | 58.40 | 57.90 / 60.64 | 46.50 / 53.90 | 51.10 / 53.20 |
| GSM8K | 78.08 | 74.98 / 77.17 | 70.12 / 70.63 | 36.13 / 38.46 |

Claim: ZipCal wins 24 of 33 comparisons (p.5); my recount of Table 2 gives 24 wins, 1 tie (AWQ HellaSwag 64.85 both), 8 losses. Losses said to be < 1%; AWQ RTE is 74.73 vs 73.47 (1.26 points). No standard deviations in Table 2. The source corpus for this table is not stated; the DSnoT comparison (App. E) reuses the same ZipCal columns and is restricted to C4/WikiText/Pile, suggesting those.

Note the AWQ W4A16 GSM8K value (36.13 random) against 70.12 for GPTQ: a collapse that the paper does not comment on, and which is at odds with Table A1 (AWQ GSM8k means 68.98 / 68.88).

### 5.2 Single-domain vs COLA, mean over tasks and calibration categories
| Table (page) | Method | Llama-3.1-8B-Inst COLA / ZipCal (Δ) | gemma-2-9b-it COLA / ZipCal (Δ) |
|---|---|---|---|
| Table 1 (p.5) | Wanda 25% | 62.47 ±0.19 / 62.94 ±0.17 (+0.47) | 61.15 ±0.81 / 61.57 ±0.82 (+0.42) |
| Table 3 (p.7) | GPTQ W4A16 | 61.02 ±0.67 / 60.89 ±0.63 (−0.13) | 60.56 ±0.86 / 61.41 ±0.85 (+0.85) |
| Table A1 (p.19) | AWQ W4A16 | 60.89 ±0.98 / 60.85 ±0.75 (−0.04) | 60.53 ±0.84 / 60.44 ±0.86 (−0.09) |
| Table A2 (p.19) | 2SSP 25% | 46.31 ±0.39 / 44.89 ±0.40 (−1.42) | 44.34 ±0.56 / 43.61 ±0.58 (−0.73) |

Dense means: 63.36 (Llama), 61.11 (gemma). All differences in the quantization rows are inside the printed standard deviations.

GPTQ W4A16 per-category means, Llama (Table 3, p.7), COLA: LangMod 61.58, Math 61.52, CommQA 60.50, NLI 60.42, KnowTran 61.05; ZipCal: 60.38, 61.51, 60.26, 61.11, 61.19. GSM8k under GPTQ ranges 63.99-71.75 (COLA) and 65.13-74.60 (ZipCal) across calibration categories; MMLU-K 54.42-58.64 (ZipCal) against dense 62.28.

### 5.3 Multi-Domain vs COLA single-domain mean — Table 4, p.8
| | Wanda | 2SSP | GPTQ W4A16 | AWQ W4A16 |
|---|---|---|---|---|
| Llama-3.1-8B-Inst COLA / ZipCal-MD (Δ) | 62.47 / 64.48 (+2.01) | 46.31 / 46.34 (+0.03) | 61.02 / 61.48 (+0.46) | 60.89 / 61.52 (+0.63) |
| gemma-2-9b-it | 61.15 / 61.98 (+0.83) | 44.34 / 44.67 (+0.33) | 60.56 / 61.54 (+0.98) | 60.53 / 60.91 (+0.38) |

The headline 64.48 exceeds the dense mean 63.36 and is driven by a single cell: MMLU-K 76.37 against dense 62.28 (+14.35). GPTQ GSM8k: 67.61 → 74.07 (+6.46). The comparison is ZipCal-MD against the *mean* of COLA single-domain runs; no COLA multi-domain or random multi-domain baseline exists.

### 5.4 Perplexity — Table 7 (p.9) and Table A3 (p.20); average over Wiki/C4/Pile
| | COLA | ZipCal-SD | ZipCal-MD |
|---|---|---|---|
| Llama-3.1-8B dense 7.15; GPTQ W4A16 | 8.09 | 8.09 | 8.67 |
| Llama AWQ W4A16 | 7.35 | 7.40 | 7.40 |
| Gemma-2-9B dense 7.93; GPTQ W4A16 | 8.27 | 8.27 | 8.67 |
| Gemma AWQ W4A16 | 15.84 | 15.75 | 15.73 |

Per-dataset GPTQ, Llama (Table A3): COLA Wiki 7.71 / C4 11.42 / Pile 5.13; ZipCal-SD 7.71 / 11.40 / 5.15; ZipCal-MD 8.59 / 12.08 / 5.34. So multi-domain calibration *hurts* GPTQ perplexity by about +0.4 to +0.6 (the paper's own Δ in Table A3: +0.58 and +0.40) while helping downstream accuracy. Gemma AWQ perplexity roughly doubles from dense (7.93 → 15.8), unexplained.

### 5.5 AlpacaEval — Table 5, p.8 (win rate / LC win rate, 805 instructions, judge = Llama-3.1-8B-Instruct itself)
Dense 50.0/28.9. GPTQ W4A16: COLA 48.8/32.2, ZipCal-SD 48.6/32.0, ZipCal-MD 49.1/32.6. AWQ W4A16: 49.1/30.6, 48.8/32.4, 49.0/30.4. Wanda: 41.3/27.4, 40.8/27.1, 41.3/27.4. 2SSP: 16.7/12.2, 10.0/7.2, 18.3/12.5.

### 5.6 Runtime
- Tables 1/3 (pp.5, 7): COLA per category on Llama-8B 5400s / 36s / 3240s / 2160s / 1380s (mean 2443s); gemma 6231 / 149 / 3400 / 2671 / 1500 (mean 2790s). ZipCal 15.2 / 2.3 / 12.3 / 9.3 / 14.5 s (mean 10.7s). Speed-up 228× and 260×; abstract says about 240× on average.
- Qwen3-8B 153× (Table A10, p.23); Llama-70B 404× (Table A11, p.24); multilingual 188× and 271× (Tables A5-A8).
- Figure 2 (p.8) and text (p.7): on WinoGrande COLA with a 70B model takes over 3 hours, ZipCal 9 seconds; 104× over a 3B model, up to 1330× over 70B.
- This is selection time only. Compression time and GPU memory are not reported.

## 6. Calibration setup and sensitivity evidence

- **Domain sensitivity (Tables 1, 3; p.6)**: matching calibration domain to task domain does not reliably give the best score; LangMod corpora are not inherently best (consistent with Bandari et al. 2024, as the paper says). Under GPTQ W4A16 the spread across calibration categories for one task is large relative to the method differences (GSM8k spread of about 8-9 points, section 5.2).
- **Language sensitivity (Tables A5-A8, pp.20-22; text p.6)**: calibration in the target language is neither necessary nor sufficient. Stated examples: MMLU-ES higher with Chinese calibration; MMLU-ZH and XNLI-ZH often peak with Spanish calibration. Under GPTQ (Table A6, p.21), Llama mean by calibration source: COLA Know-ES 47.52, Know-ZH 51.12, Comm-ZH 50.09; ZipCal 47.12, 50.73, 49.70 (dense 50.13). See the data-integrity caveat in section 12 before citing these.
- **Sequence length (App. B, Fig. A1, p.14-15)**: $w \in [16, 2048]$ at $k=128$. Performance "flat even at $w=16$" for Wanda, GPTQ, AWQ; 2SSP needs the longest context. Stated as in line with Oh and Oh 2025. Figure only, no table.
- **Sample count (App. B, Fig. A2, p.15)**: $k \in [16, 2048]$ at $w=2048$ (figure axis shows 16-1024). Stable for all but 2SSP. Math under 2SSP: 38% with 16 samples vs 31% with 1024 (text p.15; the Math panel's printed axis ticks run 0.20-0.30, so the 38% figure is not consistent with the axis as extracted).
- **Length control (Table 6, p.9)**: all source samples truncated to $l=64$ tokens before selection. Llama-3.1-8B-Instruct: GPTQ W4A16 COLA 58.40 ±0.15 vs ZipCal 57.97 ±0.15 (−0.43); AWQ 58.01 vs 60.57 (+2.56); Wanda 62.96 vs 60.06 (−2.90); 2SSP 40.39 vs 42.86 (+2.47). ZipCal picks longer samples (median 30 vs 23 tokens HellaSwag; 171 vs 76 BoolQ, p.8; Boxes C.1/C.2 pp.16-17 give 30.0 vs 23.0 with 1455 vs 927 unique words, and 171.5 vs 76.0 with 8451 vs 4204 unique words), so length is a real confound; with it removed the sign of the effect is mixed.
- **Random-sample saturation (App. D, p.17)**: Wanda masks from 128 random and 1024 random samples overlap about 98-99%; i.e. more random samples do not change the statistics.

## 7. 2 / 3 / 4-bit comparison

**None.** The only quantization setting anywhere in the paper is W4A16 (GPTQ and AWQ). No 2-bit, 3-bit, mixed-precision or activation-quantization results. At 4 bits the calibration-selection effect is within seed noise (section 5.2). Whether tail coverage matters more below 4 bits is untested here.

## 8. Cross-layer / cross-block error and error propagation

Not addressed. GPTQ is described only as layer-wise reconstruction (p.4); there is no discussion of accumulated quantization error, whether calibration activations come from the quantized or full-precision prefix, or block-wise objectives. The only layer-resolved evidence is for *pruning masks* (p.9, App. D p.17): overlap between random- and ZipCal-calibrated Wanda masks is about 90% (random vs COLA about 96%), falling to 85-94% in `o_proj` and `down_proj`, described as "the layers where each sub-block's output rejoins the stream". No equivalent analysis for GPTQ Hessians or AWQ scales.

## 9. Mechanistic claims (p.9; App. D pp.16-18)

- KL divergence between the $k=128$ calibration token distribution and the full dataset, split into head (top 10% most frequent tokens) and tail (remaining 90%), on BoolQ, WinoGrande, ARC-C, GSM8K, HellaSwag: KL(tail) drops by 3.3-61.0% (HellaSwag 16.40 → 7.87); KL(head) rises by 62.1-168.1% (HellaSwag 1.02 → 2.73). Direction of the KL and the baseline (presumably random) are not specified.
- Calibration entropy vs post-compression performance drop: Pearson $\rho = 0.94$, $p \le 0.005$. Rare-token counts "only weakly predictive". The number of points, which compression methods, and how entropy is computed are not given.
- "Increasing entropy in the activations" (p.9) is asserted; no activation statistics are shown.
- Fig. 1 (p.4), A3 (16 samples), A4 (1024 samples) (p.16): rank-frequency plots; at 16 samples ZipCal is "the only one capable of covering more than half of the original vocabulary"; COLA's distribution resembles random (App. C p.15).

## 10. Hidden assumptions and implementation details

- Token-type coverage is assumed to be a proxy for activation/Hessian diversity; never measured for quantization.
- The greedy rule favours long samples; tie-breaking adds to this.
- Calibration sets are fixed per corpus and shared across models, yet the vocabulary is built from tokens, so the set depends on the tokenizer used for selection; which tokenizer is not stated.
- Multi-Domain stage 2 starts from a random sample (Alg. 2 line 6) and uses an external sentence encoder (all-MiniLM-L6-v2), so "model-agnostic" means "independent of the model being compressed".
- $w$ treated as constant in the complexity bound.
- Random is compared only in Table 2 (one model, no variance); every other table compares against COLA.

## 11. Buried in the appendices

- Table A3 (p.20): Multi-Domain calibration worsens GPTQ perplexity (8.09 → 8.67 Llama, 8.27 → 8.67 Gemma) and 2SSP perplexity (16.32 → 18.52; 12.74 → 14.18). Main-text Table 7's Δ column reports "our best" vs COLA, which hides this.
- Table A2 (p.19): single-domain ZipCal is worse than COLA under 2SSP on both models (−1.42, −0.73); ANLI −6.89 and −4.32.
- Table A9 (p.22): multilingual Multi-Domain under GPTQ on Llama is −2.64 on average, with XQuAD-ZH 29.94 → 14.92 (−15.02) and XQuAD-ES −7.31.
- Table A11 (p.24) 70B single-domain: differences are essentially zero for Wanda/AWQ.
- App. E / Table A4 (p.20): vs "DSnoT" means Wanda 60.14 vs 62.20, GPTQ 59.24 vs 60.22, AWQ 56.25 vs 57.55; ANLI +18.34 under Wanda.
- Limitations (p.10) lists three model families including Qwen3-8B; sanitisation may need tuning for non-alphabetic scripts; MoE and multimodal untested.

## 12. Data-integrity concerns found while reading (my observations, verified against the extracted tables)

These matter before citing any number from this paper.

1. **Constant-offset tables.** In Tables A5-A8 (Llama rows), each ZipCal row equals the COLA row plus one constant across all three calibration sources. Example, Table A6 MMLU-ES: COLA 53.12 / 51.88 / 51.75, ZipCal 51.50 / 50.26 / 50.13 (each exactly −1.62). Table A5 XQuAD-ES: 34.30 / 34.92 / 33.31 vs 38.18 / 38.80 / 37.19 (each +3.88). Independent calibration sets would not produce this.
2. **Identical Δ columns across quantizers.** Tables A6 (GPTQ) and A7 (AWQ) have the same per-task Δ for Llama (−1.62, −0.29, −1.24, +6.87, −6.81, −0.28, −1.69, +1.90; mean −0.40) and for gemma (+1.37, −0.85, −0.34, +1.08, −0.71, −0.40, 0.00, −0.04; mean +0.02).
3. **Table A10 (Qwen3-8B)**: in every row and every compression method the Math column equals LangMod + 0.70 and NLI equals LangMod + 0.81; MMLU-M and MMLU-K rows are identical across COLA/ZipCal and across all four compression methods. Dense ARC-C 63.05 is higher than dense ARC-E 43.64 and equals the 70B model's dense ARC-C (Table A11).
4. **Table A11/A12 (70B)**: COLA columns again follow fixed offsets (Math = LangMod + 0.4 or 0.5, NLI = LangMod + 0.5 or 0.6). The 70B COLA GSM8k means (75.82 Wanda, 67.61 GPTQ, 68.98 AWQ) are identical to the 8B values in Tables 1, 3, A1. In Table A12, ZipCal-MD equals the dense score exactly on most rows (GSM8k 88.32, HellaSwag 78.16, OBQA 48.80, BoolQ 88.31, RTE 79.78, ARC-E 80.26, MMLU-K 80.50). Table A11 GPTQ "Mean" row for ZipCal (67.32 ... 67.51, Δ −1.81) does not match its own task rows (all Δ within ±0.9). The 2SSP MMLU-K ZipCal row (78.70 / 78.95 / 78.75 / 78.90 / 78.85, Δ +16.88) duplicates the Wanda MMLU-K ZipCal row. RTE Δ printed as "0.95" where the values imply −0.95.
5. **Tables 1 and 3**: the MMLU-M rows are identical under Wanda and GPTQ for both models (e.g. Llama COLA 23.33 / 24.44 / 23.01 / 21.85 / 23.33), and gemma's ZipCal MMLU-M mean 26.27 in both.
6. **Table 2 vs Table A4**: the "DSnoT" GPTQ and AWQ columns coincide with Table 2's Random columns on most tasks (GPTQ: 23.33, 70.12, 64.23, 42.02, 83.53, 71.75, 50.03 identical; AWQ: 23.12, 36.13, 51.41, 76.47 identical).
7. **Dense baselines disagree**: Table 2 gives dense WinoGrande 73.56, ARC-E 82.24, ARC-C 53.75, BoolQ 85.41, mean 64.73; Tables 1/3/4 give 69.46, 73.86, 51.71, 84.46, mean 63.36 for the same model. Table A2 prints gemma dense mean 65.07 against 61.11 elsewhere.
8. **Table 7 vs Table A3**: Δ for 2SSP is −0.51 / −0.33 in Table 7 and +2.20 / +1.44 in A3; GPTQ +0.00 / 0.00 vs +0.58 / +0.40 (different definitions of Δ, but the main text presents the favourable one).
9. **Table 4**: MMLU-K 76.37 after Wanda pruning vs 62.28 dense.
10. **Naming**: the generative baseline of Ji et al. 2025 is called "DSnoT"; DSnoT is the name of the method in Zhang et al. 2024b, which is also in the reference list (p.13).

Tables extracted cleanly (no garbling); the anomalies above are in the printed values, not extraction artefacts, as far as text extraction can tell. I did not view the rendered PDF pages.

## 13. Contradictions with other work, as stated by the paper

- Agrees with Bandari et al. 2024 that C4/LangMod corpora are not optimal for downstream tasks (p.2, p.6), but contradicts the natural inference drawn from it and from Zhang et al. 2024a / Williams et al. 2026 that calibration should mirror the target domain: domain-matched calibration "does not universally hold the best performance" (p.6). Extends this to language (p.6).
- Against COLA (He et al. 2025): model-dependent activation signals are not needed; COLA's selected distribution looks like random sampling (App. C p.15) and COLA "exhibit[s] some capability shifts at larger sample sizes" (p.15).
- Consistent with Oh and Oh 2025 on sequence length (p.14).
- Rare-token count is not predictive, entropy is (p.9, p.17), which sits awkwardly with the paper's own vocabulary-coverage objective.

## 14. Limitations and open questions

- No sub-4-bit evidence; the 4-bit effects are within noise. Does tail coverage change GPTQ Hessian conditioning or AWQ scale search at 2-3 bits? Untested.
- No quantizer-side diagnostics (Hessian spectrum, per-layer reconstruction error, activation outlier counts).
- No random baseline in the multi-domain, multilingual, 70B, Qwen or perplexity experiments.
- Length confound only partially controlled (Table 6, mixed sign).
- Self-judged AlpacaEval (acknowledged p.7).
- Multi-Domain improves accuracy but degrades GPTQ perplexity; the trade-off is not discussed.
- Numerical anomalies in section 12 make the appendix tables (A5-A12) unsafe to cite without checking the released code or a later version.
