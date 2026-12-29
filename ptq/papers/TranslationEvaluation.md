# The Uneven Impact of Post-Training Quantization in Machine Translation

- **PDF file:** `ptq/inbox/pdf/TranslationEvaluation.pdf` (read via `ptq/inbox/text/TranslationEvaluation.txt`, page-marked)
- **Title on page 1:** "The Uneven Impact of Post-Training Quantization in Machine Translation" (consistent with the filename: it is an evaluation paper on MT, not a new PTQ method)
- **Authors:** Benjamin Marie and Atsushi Fujita
- **Affiliations:** NICT (superscript 1 attached to Fujita). Footnote p.1: work partly conducted by the first author during a research visit to NICT. Correspondence: first author, kaitchup.com address.
- **Venue/date/arXiv:** arXiv:2508.20893v1 [cs.CL], 28 Aug 2025 (p.1 margin stamp). No venue printed.

## Read coverage

- 11 PDF pages, all read: main text pp.1-9, references pp.9-11, Appendix A p.11.
- Only one appendix (A, four lines: pointer to a score dataset and SacreBLEU signatures). No further appendices exist.
- Tables 1-8 extracted one cell per line; rows/columns are reconstructable and I checked several against in-text deltas (they match), but I read them from text, not from the rendered PDF. No figures in the paper.
- The text file header mentions "Three-page excerpts: text/2508.20893/index.md"; I did not open that; the .txt itself contains all 11 pages.

## Core problem

Purely empirical study: how does weight-only PTQ of LLMs affect machine translation quality across languages (high vs low resource), model sizes (1.7B-70B), PTQ toolchains (AWQ, bitsandbytes NF4, GGUF K-quants with imatrix, AutoRound), and bit-widths (4-bit and 2-bit)? Secondary: interaction with decoding temperature/top-p, and with the language of the calibration set. No new algorithm is proposed.

## Mathematics

The paper has only the textbook symmetric uniform quantizer (Section 2, p.2):

$$w_q = \mathrm{round}\!\left(\frac{w}{s}\right),\qquad \hat w = s\, w_q,\qquad s = \frac{\max(|w|)}{2^{N-1}-1}$$

with $w_q$ clamped to $[-2^{N-1}+1,\ 2^{N-1}-1]$ and $N$ the bit-width. It notes per-tensor scale vs group-wise scales (groups of e.g. 128 input channels, each with its own $s$). Nothing is derived; no error analysis, no objective, no Hessian/activation formulation. GPTQ and AWQ are mentioned in one sentence as error-minimising extensions (p.2).

Nothing to derive beyond: per-element rounding error is bounded by $s/2$, so error scales with $\max|w|/(2^{N-1}-1)$ per group [FROM MEMORY, standard; not stated in the paper].

## Algorithm / protocol (pseudocode of the evaluation, not a method)

```
for model in {Qwen3-1.7B, Qwen3-8B, Llama-3.1-8B-Instruct, Qwen3-32B, Llama-3.3-70B}:
    variants = {FP baseline,
                4-bit: AWQ (AutoAWQ, zero-point, group 128),
                       BnB NF4 (nested/double quantization on),
                       GGUF Q4_K_M + imatrix,
                       AutoRound (group 128),
                2-bit: GGUF Q2_K + imatrix,
                       AutoRound (group 32)}
    for v in variants:
        for lang in 55 WMT24++ languages, both directions (En->Xx, Xx->En):   # 110 directions
            translate with one fixed simple prompt + model chat template,
                Qwen3 reasoning mode disabled, greedy decoding
            score with COMET wmt22-comet-da (also chrF, BLEU via SacreBLEU)
report 6 languages: ja_JP, fr_FR, pl_PL, bn_IN, ml_IN, zu_ZA
```

All from Sections 4.1-4.3, pp.3-4. AutoAWQ supports only 4-bit; bitsandbytes has no 2-bit (p.4), hence 2-bit tables contain only GGUF and AutoRound.

## Calibration setup

| Method | Calibration data | Samples | Seq length | Other | Page |
|---|---|---|---|---|---|
| GGUF imatrix (main tables) | WikiText, random | 20k samples | context 512, batch 512 | Q4_K_M, Q2_K | p.4 |
| AutoRound | not named in Sec 4.3; Limitations says calibration data for imatrix and AutoRound are "generic Wikipedia or FineWeb snippets" (p.8) | 512 | max 4096 | 512 iterations; group 32 (2-bit), 128 (4-bit) | p.4 |
| AWQ (AutoAWQ) | not stated | not stated | not stated | zero points, group 128 | p.4 |
| BnB NF4 | calibration-free | - | - | nested quantization | p.4 |
| GGUF imatrix (Sec 6 calibration-language study) | HuggingFaceFW/fineweb-2, English or Bengali | "10k tokens" randomly sampled (footnote 19, p.5) | not stated | Llama-3.1-8B-Instruct only | p.5 |

Note the unit mismatch: 20k *samples* (main) vs 10k *tokens* (Sec 6). 10k tokens is a very small imatrix calibration set.

## Empirical numbers (COMET, wmt22-comet-da)

### Table 1 (p.6): English -> X, 4-bit

| Model | PTQ | ja | fr | pl | bn | ml | zu |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | FP | 80.4 | 74.2 | 64.7 | 50.1 | 35.9 | 27.3 |
| | AWQ | 78.5 | 72.5 | 60.1 | 44.7 | 32.3 | 25.8 |
| | BnB | 79.6 | 73.3 | 61.5 | 45.9 | 32.3 | 24.9 |
| | GGUF | 79.7 | 74.3 | 64.2 | 48.5 | 35.8 | 26.0 |
| | AutoRound | 78.2 | 73.3 | 62.2 | 45.8 | 31.3 | 27.7 |
| Qwen3-8B | FP | 85.7 | 80.8 | 78.6 | 76.1 | 57.9 | 42.0 |
| | AWQ | 85.0 | 80.1 | 77.6 | 74.1 | 55.4 | 41.9 |
| | BnB | 85.4 | 80.0 | 77.6 | 74.0 | 55.1 | 43.0 |
| | GGUF | 85.6 | 80.6 | 78.2 | 75.2 | 56.4 | 40.6 |
| | AutoRound | 85.4 | 80.3 | 77.9 | 74.4 | 55.2 | 40.0 |
| Llama-3.1-8B | FP | 81.6 | 77.7 | 78.0 | 75.6 | 57.9 | 45.5 |
| | AWQ | 80.5 | 77.5 | 76.6 | 73.0 | 55.7 | 42.6 |
| | BnB | 80.8 | 77.3 | 76.0 | 73.3 | 55.9 | 45.1 |
| | GGUF | 81.2 | 77.2 | 77.7 | 74.6 | 55.0 | 44.0 |
| | AutoRound | 80.3 | 77.4 | 77.0 | 74.1 | 54.6 | 44.9 |
| Qwen3-32B | FP | 87.1 | 81.7 | 81.8 | 80.0 | 65.4 | 54.9 |
| | AWQ | 86.5 | 81.6 | 81.5 | 79.6 | 64.7 | 54.4 |
| | BnB | 86.8 | 81.5 | 81.4 | 79.6 | 64.5 | 51.9 |
| | GGUF | 87.2 | 81.7 | 81.7 | 79.8 | 65.4 | 54.1 |
| | AutoRound | 86.8 | 81.7 | 81.8 | 79.6 | 64.9 | 52.8 |
| Llama-3.3-70B | FP | 85.6 | 81.0 | 82.9 | 80.9 | 67.6 | 67.5 |
| | AWQ | 85.2 | 80.8 | 82.7 | 80.5 | 67.0 | 66.8 |
| | BnB | 84.8 | 80.5 | 81.9 | 79.3 | 65.1 | 65.5 |
| | GGUF | 85.4 | 80.9 | 82.4 | 80.5 | 67.2 | 67.1 |
| | AutoRound | 85.5 | 80.8 | 82.7 | 80.5 | 67.4 | 66.9 |

### Table 2 (p.6): X -> English, 4-bit

| Model | PTQ | ja | fr | pl | bn | ml | zu |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | FP | 79.3 | 81.6 | 77.9 | 78.4 | 76.2 | 43.8 |
| | AWQ | 78.4 | 80.9 | 76.9 | 75.7 | 73.0 | 44.0 |
| | BnB | 78.7 | 81.3 | 77.3 | 76.9 | 74.4 | 43.7 |
| | GGUF | 79.2 | 81.4 | 77.6 | 78.0 | 75.4 | 43.5 |
| | AutoRound | 79.0 | 81.0 | 77.0 | 76.8 | 74.1 | 42.9 |
| Qwen3-8B | FP | 82.6 | 84.0 | 81.5 | 83.6 | 82.5 | 54.8 |
| | AWQ | 82.1 | 83.6 | 81.1 | 83.0 | 81.9 | 52.7 |
| | BnB | 82.3 | 83.7 | 81.2 | 83.0 | 81.6 | 54.0 |
| | GGUF | 82.5 | 84.0 | 81.2 | 83.4 | 82.4 | 53.4 |
| | AutoRound | 82.3 | 83.6 | 81.2 | 82.9 | 81.6 | 52.5 |
| Llama-3.1-8B | FP | 79.3 | 81.6 | 79.1 | 72.2 | 71.8 | 58.4 |
| | AWQ | 78.2 | 81.0 | 78.3 | 68.2 | 62.5 | 57.0 |
| | BnB | 77.8 | 81.3 | 77.9 | 64.5 | 62.1 | 56.3 |
| | GGUF | 78.5 | 81.7 | 78.9 | 68.0 | 68.8 | 57.8 |
| | AutoRound | 77.7 | 81.2 | 78.5 | 61.0 | 67.1 | 57.0 |
| Qwen3-32B | FP | 82.8 | 84.4 | 82.4 | 84.6 | 84.2 | 62.4 |
| | AWQ | 82.7 | 84.5 | 82.5 | 84.4 | 84.0 | 62.4 |
| | BnB | 82.5 | 84.1 | 82.2 | 84.5 | 83.9 | 62.4 |
| | GGUF | 82.8 | 84.4 | 82.5 | 84.1 | 83.9 | 62.2 |
| | AutoRound | 82.8 | 84.5 | 82.4 | 84.3 | 84.0 | 61.9 |
| Llama-3.3-70B | FP | 80.9 | 83.3 | 81.1 | 82.6 | 82.2 | 66.9 |
| | AWQ | 80.8 | 83.3 | 81.2 | 82.7 | 82.2 | 66.7 |
| | BnB | 80.0 | 82.5 | 80.2 | 78.2 | 79.4 | 60.7 |
| | GGUF | 80.8 | 83.2 | 80.9 | 82.6 | 82.0 | 66.3 |
| | AutoRound | 81.2 | 83.4 | 81.2 | 82.7 | 82.0 | 66.3 |

### Table 3 (p.7): English -> X, 2-bit

| Model | PTQ | ja | fr | pl | bn | ml | zu |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | FP | 80.4 | 74.2 | 64.7 | 50.1 | 35.9 | 27.3 |
| | GGUF Q2_K | 69.4 | 66.2 | 48.2 | 30.8 | 23.7 | 31.2 |
| | AutoRound | 33.1 | 34.8 | 32.9 | 28.6 | 24.5 | 27.1 |
| Qwen3-8B | FP | 85.7 | 80.8 | 78.6 | 76.1 | 57.9 | 42.0 |
| | GGUF Q2_K | 83.7 | 79.2 | 72.5 | 59.9 | 40.6 | 37.7 |
| | AutoRound | 47.0 | 63.9 | 49.7 | 34.4 | 31.9 | 32.4 |
| Llama-3.1-8B | FP | 81.6 | 77.7 | 78.0 | 75.6 | 57.9 | 45.5 |
| | GGUF Q2_K | 72.7 | 73.4 | 66.8 | 46.2 | 39.3 | 35.5 |
| | AutoRound | 39.6 | 45.0 | 39.6 | 32.9 | 27.7 | 29.6 |
| Qwen3-32B | FP | 87.1 | 81.7 | 81.8 | 80.0 | 65.4 | 54.9 |
| | GGUF Q2_K | 86.0 | 80.5 | 78.1 | 74.7 | 56.1 | 44.0 |
| | AutoRound | 81.1 | 75.0 | 68.0 | 54.5 | 37.3 | 39.0 |
| Llama-3.3-70B | FP | 85.6 | 81.0 | 82.9 | 80.9 | 67.6 | 67.5 |
| | GGUF Q2_K | 84.2 | 79.8 | 81.0 | 78.9 | 63.2 | 58.7 |
| | AutoRound | 81.7 | 78.7 | 75.5 | 68.4 | 54.0 | 41.8 |

### Table 4 (p.7): X -> English, 2-bit

| Model | PTQ | ja | fr | pl | bn | ml | zu |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | FP | 79.3 | 81.6 | 77.9 | 78.4 | 76.2 | 43.8 |
| | GGUF Q2_K | 71.9 | 77.8 | 70.9 | 59.6 | 56.2 | 41.6 |
| | AutoRound | 43.0 | 43.6 | 37.3 | 42.1 | 38.9 | 35.5 |
| Qwen3-8B | FP | 82.6 | 84.0 | 81.5 | 83.6 | 82.5 | 54.8 |
| | GGUF Q2_K | 80.9 | 82.8 | 79.7 | 81.3 | 79.8 | 44.0 |
| | AutoRound | 71.4 | 74.3 | 70.1 | 64.6 | 58.7 | 38.0 |
| Llama-3.1-8B | FP | 79.3 | 81.6 | 79.1 | 72.2 | 71.8 | 58.4 |
| | GGUF Q2_K | 76.3 | 79.9 | 76.0 | 70.2 | 68.1 | 47.6 |
| | AutoRound | 55.8 | 54.3 | 50.8 | 37.5 | 43.0 | 38.3 |
| Qwen3-32B | FP | 82.8 | 84.4 | 82.4 | 84.6 | 84.2 | 62.4 |
| | GGUF Q2_K | 81.0 | 83.1 | 78.8 | 79.9 | 79.5 | 57.1 |
| | AutoRound | 80.7 | 82.1 | 79.7 | 81.7 | 79.8 | 51.1 |
| Llama-3.3-70B | FP | 80.9 | 83.3 | 81.1 | 82.6 | 82.2 | 66.9 |
| | GGUF Q2_K | 80.1 | 82.1 | 80.3 | 80.5 | 80.7 | 61.8 |
| | AutoRound | 79.9 | 81.5 | 79.4 | 79.6 | 80.1 | 59.8 |

### Tables 5 and 6 (p.8): Llama-3.1-8B-Instruct, X -> En, temperature/top-p sweep

Selected COMET rows (Table 5), T/top-p = 0.0/1.0 and 0.8/1.0:

| Model | T/top-p | ja | fr | bn |
|---|---|---|---|---|
| Original | 0.0/1.0 | 79.2 | 81.7 | 72.4 |
| Original | 0.8/1.0 | 77.9 | 81.2 | 70.9 |
| Q4_K_M | 0.0/1.0 | 78.7 | 81.5 | 67.5 |
| Q4_K_M | 0.8/1.0 | 77.6 | 81.1 | 66.1 |
| Q2_K | 0.0/1.0 | 76.4 | 80.1 | 70.0 |
| Q2_K | 0.8/1.0 | 74.3 | 79.3 | 67.8 |

chrF (Table 6) at 0.0/1.0: Original ja 45.5 / fr 58.93 / bn 32.61; Q4_K_M 43.8 / 59.0 / 18.7; Q2_K 41.8 / 56.9 / 34.3. Full grids (5 temperatures x 2 top-p) are in the PDF; not all copied here.

### Tables 7 and 8 (p.9): calibration language, Llama-3.1-8B-Instruct, GGUF imatrix from fineweb-2

| Direction | Quant | Calib lang | fr | bn |
|---|---|---|---|---|
| En -> X (Table 7) | Original | - | 77.7 | 75.6 |
| | Q4_K_M | English | 77.2 | 75.1 |
| | Q4_K_M | Bengali | 77.3 | 75.1 |
| | Q2_K | English | 73.8 | 44.9 |
| | Q2_K | Bengali | 73.5 | 48.0 |
| X -> En (Table 8) | Original | - | 81.7 | 72.4 |
| | Q4_K_M | English | 81.6 | 63.9 |
| | Q4_K_M | Bengali | 81.6 | 65.8 |
| | Q2_K | English | 79.8 | 72.3 |
| | Q2_K | Bengali | 80.2 | 71.5 |

### Headline claims in text (pp.4-5, p.8)

- Smallest model loses "up to 5 COMET points" at 4-bit; Qwen3-32B and Llama-3.3-70B "rarely lose more than one point" (p.4-5).
- "Inverse-performance law": the worse a language's baseline, the more it loses (p.5).
- BnB competitive at 8B, worst at 70B (p.5). In Table 2 Llama-3.3-70B BnB: bn->en -4.4, zu->en -6.2 while AWQ/GGUF/AutoRound are within about 0.6.
- Qwen3-8B GGUF 2-bit En->X: about -2 on ja/fr vs about -17 on bn/ml (p.5; Table 3 gives -2.0, -1.6, -16.2, -17.3).
- Llama-3.1-8B BnB 4-bit X->En: ja -1.5, fr -0.3, bn -7.7, ml -9.7 (p.5; matches Table 2).
- GGUF is the most consistent across sizes and bit-widths (abstract, p.8 conclusion).

## 2 / 3 / 4-bit differences

- **No 3-bit results anywhere.** Only "4-bit" and "2-bit" settings.
- **4-bit:** for >=32B models nearly lossless on all six languages except isolated cases (BnB at 70B; BnB/AutoRound on Qwen3-32B zu: -3.0/-2.1 En->zu, Table 1). For <=8B models high-resource pairs lose roughly 0-2 points; low-resource lose 2-11 (worst: Llama-3.1-8B AutoRound bn->en 72.2 -> 61.0, Table 2).
- **2-bit, GGUF Q2_K:** still usable for high-resource pairs even at 8B (Qwen3-8B ja 85.7 -> 83.7), but low-resource collapse (Llama-3.1-8B En->bn 75.6 -> 46.2; Qwen3-1.7B En->bn 50.1 -> 30.8), Table 3. At 70B: at most -8.8 (En->zu), otherwise <= 4.4.
- **2-bit, AutoRound (group 32):** catastrophic for <=8B models, including high-resource pairs (Qwen3-1.7B En->ja 80.4 -> 33.1; Llama-3.1-8B En->fr 77.7 -> 45.0), Table 3; much better at 32B/70B but still clearly behind Q2_K into low-resource targets (70B En->zu 41.8 vs 58.7). Into English at 32B it is on par or slightly better than Q2_K on pl/bn/ml (79.7/81.7/79.8 vs 78.8/79.9/79.5, Table 4).
- **Important caveat not stated in the paper:** GGUF "Q2_K" and "Q4_K_M" are mixed-precision K-quant recipes whose effective bits per weight exceed the nominal 2 and 4 (Q2_K keeps some tensors at higher precision), whereas AutoRound 2-bit with group 32 is closer to a true uniform 2-bit plus scale/zero-point overhead [FROM MEMORY]. The paper reports no bits-per-weight or file sizes, so the "GGUF wins at 2-bit" conclusion is not an equal-budget comparison. The paper itself calls it "surprising" that Q2_K is strong (p.2) without explaining it.
- **Non-monotonic anomaly (not discussed by the authors):** for Llama-3.1-8B bn->en, GGUF 2-bit beats GGUF 4-bit: 70.2 (Table 4) vs 68.0 (Table 2); 70.0 vs 67.5 COMET and 34.3 vs 18.7 chrF (Tables 5, 6); 72.3 vs 63.9 with English fineweb-2 calibration (Table 8). The chrF of 18.7 against a baseline of 32.61 suggests the Q4_K_M model systematically fails on Bengali source (e.g. not translating), i.e. a failure mode rather than graded degradation. This is my inference; the paper says nothing.

## Calibration-sensitivity evidence

1. **Calibration language (Sec 6, Tables 7-8, pp.5, 7, 9).** Authors' claims: at 4-bit the language is irrelevant ("within 0.2 points"); at 2-bit Bengali calibration helps Bengali (En->bn 44.9 -> 48.0, +3.1); French unaffected.
2. **The text contradicts its own Table 8.**
   - Text (p.7) says for translation into English at 2-bit, Bengali calibration gives "a 0.8 point gain over English calibration (71.5 vs. 72.3)". Table 8 has English = 72.3, Bengali = 71.5, i.e. Bengali calibration is 0.8 *worse*.
   - Text (p.5) says Q4_K_M differences are within 0.2 in both directions; Table 8 has bn->en 63.9 (English) vs 65.8 (Bengali), a 1.9 gap.
   - So the only clean support for "language-matched calibration helps at 2-bit" is the single En->bn cell (+3.1), single run, with 10k calibration tokens.
3. **Calibration dataset/size sensitivity, visible only by cross-referencing tables (not discussed by the authors).** Same model, same GGUF recipe, English calibration, different corpus and size (WikiText 20k samples in Tables 1-4 vs fineweb-2 10k tokens in Tables 7-8):

   | Cell | WikiText imatrix | fineweb-2 En imatrix |
   |---|---|---|
   | Q4_K_M En->fr | 77.2 (T1) | 77.2 (T7) |
   | Q4_K_M En->bn | 74.6 (T1) | 75.1 (T7) |
   | Q2_K En->fr | 73.4 (T3) | 73.8 (T7) |
   | Q2_K En->bn | 46.2 (T3) | 44.9 (T7) |
   | Q4_K_M fr->en | 81.7 (T2) | 81.6 (T8) |
   | Q4_K_M bn->en | 68.0 (T2) | 63.9 (T8) |
   | Q2_K fr->en | 79.9 (T4) | 79.8 (T8) |
   | Q2_K bn->en | 70.2 (T4) | 72.3 (T8) |

   High-resource cells move <= 0.4; Bengali cells move 0.5-4.1. Calibration-set sensitivity is concentrated in the low-resource language, and is as large as the calibration-language effect the paper highlights. Also Table 5 reports Q4_K_M bn->en = 67.5 at T=0, a third value for nominally the same configuration as Table 2 (68.0), giving a rough feel for run-to-run noise (about 0.5).
4. Limitations (p.8) concede calibration data are generic Wikipedia/FineWeb snippets, biasing toward short well-formed Latin-script text.

## Cross-layer / cross-block error interaction, error propagation

Nothing. No layer-wise analysis, no reconstruction-error measurements, no discussion of error accumulation across blocks. The only propagation-like remark is at the decoding level: "early experiments" (no numbers) found beam search magnifies rounding errors into larger syntactic deviations while greedy decoding can hide them (Limitations, p.8).

## Decoding interaction (Sec 5, p.5; Tables 5-6, p.8)

- Temperature in {0, 0.2, 0.4, 0.6, 0.8}, top-p in {1.0, 0.95}; Llama-3.1-8B-Instruct; ja/fr/bn -> en.
- Claims: temperature dominates top-p; no strong interaction with quantization; ranking of weight formats stable.
- Text says T=0 -> 0.8 costs "roughly 1.3-1.6 points in Japanese and French and 1.4-1.5 in Bengali". Table 5 at top-p 1.0 gives: Original ja -1.3, fr -0.5, bn -1.5; Q4_K_M ja -1.1, fr -0.4, bn -1.4; Q2_K ja -2.1, fr -0.8, bn -2.2. So French is well below the stated range and Q2_K degrades more with temperature than FP (about 1.5-1.6x), mild evidence *for* an interaction the text denies.

## Compute cost

Not reported: no quantization wall-clock, GPU type, memory, model sizes on disk, bits per weight, or inference speed.

## Hidden assumptions and implementation details

- Weight-only PTQ; activations and KV cache untouched (p.2).
- One fixed simple prompt for all models, each model's chat template; Qwen3 thinking mode disabled (footnotes 9-10, p.4).
- Greedy decoding for main results (p.8).
- COMET wmt22-comet-da only in the paper body; the authors themselves warn COMET can score non-translations, empty outputs or source-language copies highly (p.3). At the low end (zu, ml, 2-bit AutoRound in the 25-45 range) scores are probably floor/noise: e.g. Qwen3-1.7B En->zu rises from 27.3 (FP) to 31.2 at Q2_K (Table 3).
- Xx->En uses WMT24++ in reverse, so sources are translationese and easier (footnote 5, p.3).
- Only 6 of 55 languages reported in the paper; authors refuse to average across language pairs (footnote 6, p.3).
- Qwen3 officially supports all WMT24++ languages except Canadian French and Zulu; Llama 3.1/3.3 officially support only en, fr, de, hi, it, pt, es, th (p.4). So "low-resource" is confounded with "unsupported by the model".
- Group size differs across bit-widths for AutoRound (32 at 2-bit, 128 at 4-bit); AWQ uses asymmetric (zero-point) group 128.
- Single run per configuration; authors say results are not bit-exact across library versions/GPU kernels (p.7). No confidence intervals or significance tests.
- Model naming inconsistency: abstract says 1.7B-70B, introduction says 1.5B-70B (p.1).
- GPTQ is cited but not evaluated.

## Findings buried outside the main narrative

- Footnote 11 (p.4): preliminary runs with Llama-3.1-Swallow-70B-Instruct-v0.3 (continual pretraining on 200B Japanese tokens) to test whether a language-specialised model is less quantization-sensitive in that language; "no clear trend emerged", model dropped. No numbers.
- Appendix A (p.11): all scores for 110 directions are in the HF dataset bnjmnmarie/wmt24pp-qtranslated-scores; translations in bnjmnmarie/wmt24pp-qtranslated (p.3-4). SacreBLEU 2.5.1 signatures for chrF (nc:6, nw:0) and BLEU (tok:13a, smooth:exp).
- Limitations (p.8): beam-search observation above; mentions Amharic as an example although Amharic is not in the reported tables.

## Contradictions with other work, as stated by the paper

- Dettmers and Zettlemoyer (2023) recommend 4-bit as the optimal trade-off, but only on English (p.3); this paper says 4-bit is not uniformly safe across languages.
- Paglieri et al. (2024) (title: outliers and calibration sets have diminishing effect) used multilingual calibration sets but evaluated only on English (p.2-3); this paper finds calibration language matters at 2-bit for the matched low-resource language.
- Marchisio et al. (2024): closest prior work, but high-resource languages, large models, no low-bit (p.3).
- Consistent with Hooker/Ahia/Ogueji et al. that compression disproportionately hurts long-tail languages (p.3).

## Limitations and open questions

Stated by authors (pp.7-8): single-run COMET; generic calibration data; fixed prompt and greedy decoding; no activation/KV-cache quantization; no human evaluation or linguistic error analysis; future: MXFP4/NVFP4 formats.

My additions:
- No equal-bits-per-weight comparison, so method ranking at "2-bit" is confounded with actual bit budget.
- No 3-bit point, so the location of the cliff between 4 and 2 bits is unknown.
- The Llama-3.1-8B Bengali-source anomaly (4-bit worse than 2-bit) is unexplained and undermines monotonic-degradation narratives; worth checking in the released per-direction score dataset.
- The calibration-language claim rests on one cell and is partly contradicted by Table 8.
- No mechanism: why low-resource languages are more fragile (no layer-wise, per-token-frequency or embedding analysis).
- Usefulness for a PTQ survey: an application-level data point that (a) calibration sensitivity grows as bits shrink and concentrates on under-represented inputs, and (b) average English perplexity-style evaluation hides large tail failures.
