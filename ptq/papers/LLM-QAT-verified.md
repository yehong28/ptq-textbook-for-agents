# LLM-QAT: Data-Free Quantization Aware Training for Large Language Models

- **PDF file:** `ptq/inbox/pdf/LLM-QAT-verified.pdf` (read via `ptq/inbox/text/LLM-QAT-verified.txt`, page-marked)
- **Title on page 1:** "LLM-QAT: Data-Free Quantization Aware Training for Large Language Models" -- matches the filename.
- **Authors (p.1):** Zechun Liu*, Barlas Oguz*, Changsheng Zhao, Ernie Chang, Pierre Stock, Yashar Mehdad, Yangyang Shi, Raghuraman Krishnamoorthi, Vikas Chandra (* equal contribution)
- **Affiliations (p.1):** Reality Labs, Meta Inc. (Liu, Zhao, Chang, Shi, Krishnamoorthi, Chandra); Meta AI (Oguz, Stock, Mehdad)
- **Venue/date as printed:** "Preprint. Under review."; arXiv:2305.17888v1 [cs.CL], 29 May 2023
- **Duplicate warning:** `ptq/inbox/pdf/LLM-QAT.pdf` and an existing note `ptq/papers/LLM-QAT.md` are also in the repo; this looks like the same paper queued twice. I did not open the other note or compare the two PDFs.

## Read coverage

15 PDF pages, all read in full: main text pp.1-9, references pp.10-12, appendix A.1-A.4 pp.13-15. Figures 1-3 were read only through their captions and extracted labels (no image inspection). Tables 1, 2 and 7 were extracted one cell per line; I reassembled rows by column order. Rows quoted below were checked against the prose where the prose cites them, but a column slip in an unquoted row is possible.

## Core problem

PTQ (RTN, GPTQ, SmoothQuant) holds up at 8 bits but degrades below that, especially when activations or the KV cache are also quantized. QAT would fix this but needs training data, which for LLMs is huge, multi-stage, or unavailable. The paper proposes (i) data-free distillation on text sampled from the full-precision model itself, (ii) a quantizer choice for LLMs (symmetric MinMax, no clipping), and (iii) quantizing the KV cache alongside weights and activations. Notation throughout is W-A-KV bits.

This is a QAT paper. Its relevance to a PTQ survey is as a baseline source (RTN/GPTQ/SmoothQuant numbers on LLaMA at W4) and as evidence on data choice and on intermediate-feature matching.

## Mathematics

**MinMax quantization, Eq. 1 (p.3):**

$$X_Q^i = \alpha \hat X_Q^i = \alpha \left\lfloor \frac{X_R^i - \beta}{\alpha} \right\rceil + \beta$$

with symmetric $\alpha = \frac{\max(|X_R|)}{2^{N-1}-1},\ \beta = 0$ and asymmetric $\alpha = \frac{\max(X_R)-\min(X_R)}{2^{N}-1},\ \beta=\min(X_R)$ (p.4).

**Clipping-based quantization, Eq. 2 (p.4):**

$$X_Q^i = \alpha \left\lfloor \mathrm{Clip}\!\left(\frac{X_R^i - \beta}{\alpha}, 0, 1\right) \right\rceil + \beta$$

with $\alpha,\beta$ statistical or learned. As printed, clipping to $[0,1]$ before rounding would leave two levels; this is presumably loose notation (my reading, not stated in the paper).

**Chosen quantizer, Eq. 3 (p.4):** symmetric MinMax for both weights and activations,

$$X_Q^i = \alpha \left\lfloor \frac{X_R^i}{\alpha} \right\rceil,\qquad \alpha = \frac{\max(|X_R|)}{2^{N-1}-1}$$

Granularity: per-channel for weights, per-token for activations, per-token for keys and values in the KV cache (Fig. 3, p.4). Derivation of the argument: the step is $\alpha \propto \max|X_R|$, so an outlier of magnitude $M$ gives step $M/(2^{N-1}-1)$ and worst-case rounding error $\alpha/2$ on every other element in the same channel/token. Clipping at $c<M$ reduces the step to $c/(2^{N-1}-1)$ but adds error $M-c$ on the outlier. The paper's empirical claim is that the second term dominates for LLMs: any clipping method gives perplexity > 10000 at the start of training and fine-tuning has trouble recovering (p.4). Per-channel/per-token scaling is what keeps the first term tolerable. No formal error analysis is given.

**Distillation loss, Eq. 4 (p.5):**

$$\mathcal L_{CE} = -\frac{1}{n}\sum_{c}\sum_{i=1}^{n} p_c^{T}(X_i)\,\log p_c^{S}(X_i)$$

over vocabulary classes $c$ and $n$ sentences in the batch. Teacher = full-precision model, student = quantized model initialized from the teacher. Soft labels are used because the sampled next token is a noisy label.

**Not stated in the PDF:** the gradient estimator through $\lfloor\cdot\rceil$ (straight-through is the obvious reading [FROM MEMORY], the paper only says the quantization function is integrated "into the gradient calculation", p.4), the distillation temperature, and whether $\alpha$ is recomputed each step (implied by MinMax).

## Algorithm (pseudocode, assembled from Sec. 2.1, 2.2, 3.1)

```
# Stage 1: data generation (Sec 2.1, Fig 1a)
for each of ~100k samples:                      # "small set (100k)", p.2
    x = [random token from vocabulary]
    while len(x) < 1024 and last(x) != EOS:     # max length 1024, p.5
        p = softmax(teacher(x))
        if len(x) <= k (k in 3..5):  t = argmax(p)      # hybrid: first 3~5 tokens top-1
        else:                        t = sample(p)      # rest sampled from full softmax
        x.append(t)
    store x
# generator is LLaMA-7B (p.5)

# Stage 2: QAT with logit distillation (Sec 2.2, Fig 1b, Fig 2)
student = copy(teacher)
for batch x:
    forward student with, for every linear layer:
        W_q = sym_minmax(W, bits_W, per output channel)
        a_q = sym_minmax(input activation, bits_A, per token)
        K, V = sym_minmax(K, bits_KV, per token), same for V     # if KV quantization on
    loss = CE(softmax(teacher(x)), softmax(student(x)))           # Eq. 4, logits only
    AdamW(lr 2e-5, cosine decay, weight decay 0), batch size 1 per GPU, 8 GPUs
```

Fig. 2 (p.3): all weights and input activations of fully-connected layers are quantized, including the gated FC in the FFN; embeddings appear outside the quantized set in the figure.

## Empirical numbers

### Table 1 (p.6): zero-shot common-sense reasoning, average of 8 tasks

Full precision: 7B 66.2 (row 1), 13B 68.0 (row 26), 30B 71.4 (row 51).

| W-A-KV | 7B RTN / SQ or GPTQ / LLM-QAT | 13B | 30B |
|---|---|---|---|
| 4-8-4 | 41.2 / SQ 43.2 / 60.7 (rows 2-4) | 44.7 / 48.7 / 63.4 (27-29) | 42.5 / 40.7 / 69.9 (52-54) |
| 4-8-8 | 61.8 / 60.4 / 64.2 (5-7) | 66.3 / 63.1 / 66.8 (30-32) | 69.1 / 66.9 / 70.5 (55-57) |
| 4-6-16 | 58.9 / 59.5 / 63.1 (8-10) | 61.0 / 62.3 / 65.5 (33-35) | 45.8 / 65.0 / 69.4 (58-60) |
| 4-8-16 | 61.9 / 60.6 / 64.4 (11-13) | 66.4 / 63.7 / 67.2 (36-38) | 69.1 / 67.3 / 70.1 (61-63) |
| 4-16-16 | 63.0 / GPTQ 60.9 / 64.4 (14-16) | 66.4 / GPTQ 67.1 / 66.7 (39-41) | 70.1 / GPTQ 70.3 / 70.1 (64-66) |
| 8-8-4 | 47.4 / 53.5 / 61.6 (17-19) | 53.2 / 56.3 / 65.4 (42-44) | 49.6 / 50.7 / 69.7 (67-69) |
| 8-8-8 | 65.6 / 66.3 / 66.0 (20-22) | 67.8 / 68.0 / 67.9 (45-47) | 70.7 / 71.1 / 70.8 (70-72) |
| 8-8-16 | 65.6 / 66.1 / 65.7 (23-25) | 68.0 / 68.0 / 68.0 (48-50) | 70.9 / 71.3 / 70.8 (73-75) |

Model sizes (Table 1): 7B 12.6 GB fp16, 3.5 GB W4, 6.5 GB W8; 13B 24.2 / 6.5 / 12.4; 30B 60.6 / 15.7 / 30.7.

### Table 2 (p.7): perplexity, C4 / WikiText2

Full precision: 7B 7.2 / 10.4, 13B 6.7 / 9.7, 30B 6.0 / 7.0 (row 1).

| W-A-KV | 7B RTN | 7B SQ or GPTQ | 7B QAT | 13B RTN | 13B SQ/GPTQ | 13B QAT | 30B RTN | 30B SQ/GPTQ | 30B QAT |
|---|---|---|---|---|---|---|---|---|---|
| 4-8-4 | 55.1 / 151.4 | 81.1 / 163.6 | 8.6 / 11.6 | 25.0 / 103.6 | 26.0 / 60.1 | 7.6 / 10.2 | 8.2 / 8.9 | 10.6 / 12.0 | 7.3 / 7.7 |
| 4-8-8 | 8.4 / 13.9 | 9.1 / 13.7 | 7.5 / 11.2 | 7.3 / 12.5 | 8.8 / 12.5 | 6.8 / 10.0 | 7.4 / 8.2 | 8.7 / 9.8 | 6.9 / 7.5 |
| 4-6-16 | 10.5 / 20.0 | 9.9 / 14.7 | 7.7 / 10.8 | 11.3 / 32.7 | 9.1 / 13.6 | 7.1 / 10.5 | 11.4 / 15.4 | 8.7 / 12.5 | 7.3 / 7.9 |
| 4-8-16 | 8.6 / 14.0 | 9.1 / 13.7 | 7.4 / 10.9 | 7.5 / 12.5 | 8.7 / 12.6 | 6.8 / 10.0 | 7.4 / 8.2 | 8.7 / 9.8 | 6.9 / 7.5 |
| 4-16-16 | 8.5 / 14.4 | GPTQ 8.4 / 17.4 | 7.4 / 10.9 | 7.3 / 11.9 | GPTQ 6.8 / 10.7 | 6.5 / 9.6 | 7.0 / 7.7 | GPTQ 6.2 / 7.9 | 6.5 / 7.3 |
| 8-8-4 | 42.1 / 105.1 | 30.8 / 77.9 | 7.6 / 10.2 | 15.4 / 43.4 | 13.9 / 40.9 | 7.5 / 11.3 | 7.0 / 7.8 | 6.7 / 7.5 | 6.8 / 7.4 |
| 8-8-8 | 7.1 / 10.7 | 7.0 / 10.5 | 7.0 / 10.3 | 6.6 / 10.0 | 6.5 / 9.8 | 7.0 / 9.4 | 6.3 / 7.3 | 6.1 / 7.1 | 6.3 / 7.1 |
| 8-8-16 | 7.3 / 10.7 | 7.0 / 10.5 | 7.0 / 10.3 | 6.8 / 10.1 | 6.5 / 9.7 | 6.5 / 9.5 | 6.3 / 7.3 | 6.1 / 7.1 | 6.3 / 7.1 |

### Table 7 (appendix A.1, p.13): 5-shot MMLU average / TriviaQA exact match

Full precision: 7B 35.2 / 57.0 (row 1), 13B 46.7 / 63.7 (row 23), 30B 57.8 / 69.9 (row mislabelled "23" in the PDF, sits between rows 44 and 46).

| W-A-KV | 7B RTN | 7B SQ | 7B QAT | 13B RTN | 13B SQ | 13B QAT | 30B RTN | 30B SQ | 30B QAT |
|---|---|---|---|---|---|---|---|---|---|
| 4-8-4 | 25.2 / 0.3 | 25.5 / 3.9 | 25.5 / 42.6 | 25.3 / 22.2 | 24.7 / 32.7 | 31.1 / 54.3 | 25.9 / 19.2 | 24.6 / 7.5 | 49.3 / 63.5 |
| 4-8-8 | 29.1 / 44.5 | 28.7 / 39.6 | 30.0 / 50.8 | 40.4 / 57.9 | 32.3 / 46.6 | 41.2 / 59.3 | 53.9 / 66.8 | 40.0 / 57.9 | 54.4 / 65.9 |
| 4-6-16 | 26.5 / 36.0 | 27.5 / 36.2 | 30.0 / 49.0 | 29.3 / 39.6 | 32.4 / 44.8 | 40.1 / 57.7 | 32.0 / 39.3 | 37.2 / 56.7 | 51.0 / 64.2 |
| 4-8-16 | 28.9 / 44.9 | 29.0 / 40.0 | 30.8 / 50.8 | 40.3 / 57.9 | 32.2 / 46.6 | 41.8 / 59.8 | 54.2 / 67.1 | 40.8 / 58.5 | 55.1 / 67.1 |
| 8-8-4 | 25.3 / 14.8 | 25.1 / 32.8 | 28.2 / 46.2 | 27.6 / 44.3 | 29.1 / 49.6 | 35.5 / 58.8 | 27.6 / 30.2 | 30.1 / 38.9 | 52.7 / 67.9 |
| 8-8-8 | 36.1 / 56.6 | 35.3 / 56.7 | 34.4 / 56.1 | 45.9 / 62.9 | 46.6 / 63.4 | 45.8 / 63.3 | 57.5 / 70.4 | 58.0 / 70.2 | 58.5 / 69.4 |
| 8-8-16 | 36.1 / 56.6 | 35.0 / 56.8 | 33.8 / 56.1 | 45.7 / 63.1 | 46.7 / 63.4 | 46.3 / 63.4 | 57.8 / 70.3 | 58.2 / 70.3 | 57.4 / 70.0 |

Table 7 has no 4-16-16 rows, so there is no GPTQ few-shot comparison.

### Ablations (7B only)

- **Table 3 (p.8), fine-tuning data, W4A6:** see calibration section below.
- **Table 4 (p.8), quantizer, W4A8 (C4 / Wiki2 / zero-shot avg):** StatsQ-W + LSQ-A 9.0 / 11.9 / 51.4 (row 2); MinMax-W + LSQ-A 9.4 / 12.8 / 48.9 (row 3); StatsQ-W + MinMax-A 8.2 / 11.0 / 56.8 (row 4); MinMax + MinMax 7.4 / 10.9 / 64.4 (row 5). Symmetry: Asym/Asym 7.3 / 10.4 / 64.3 (row 6), Sym-W/Asym-A 7.4 / 11.0 / 63.9 (row 7), Asym-W/Sym-A 7.4 / 10.9 / 64.3 (row 8), Sym/Sym 7.4 / 10.9 / 64.4 (row 9, identical to row 5).
- **Table 5 (p.9), distillation target, W4A6 (C4 / Wiki2 / avg):** Label 8.1 / 11.9 / 62.4; Label+Attention 8.8 / 18.6 / 61.1; Label+Hidden 10.9 / 16.2 / 37.7; Label+Logits 7.8 / 11.0 / 63.2; Logits 7.7 / 10.8 / 63.1; Logits+Attention 7.9 / 12.2 / 61.1; Logits+Hidden 22.3 / 52.6 / 34.9; Logits+Hidden+Attention 21.9 / 46.0 / 38.2.
- **Table 6 (p.9), SmoothQuant combination, zero-shot avg:** 4-8-16: RTN 61.9, SQ 60.6, QAT 64.4, QAT+SQ 63.6 (rows 2-5). 4-4-16: RTN 36.7, SQ 46.6, QAT 37.6, QAT+SQ 49.2 (rows 6-9). 4-4-4: RTN 36.6, SQ 37.4, QAT 39.5, QAT+SQ 44.3 (rows 10-13).
- **Table 8 (appendix A.2, p.14), KV cache memory at fp16 / 8-bit / 4-bit:** 7B: 1k 0.25 / 0.13 / 0.06 GB; 32k 8.00 / 4.00 / 2.00 GB. 13B: 1k 0.39 / 0.20 / 0.10; 32k 12.50 / 6.25 / 3.13. 30B: 1k 0.76 / 0.38 / 0.19; 32k 24.38 / 12.19 / 6.09. Linear in length.

## Calibration / data setup and sensitivity

- **QAT data:** generated by LLaMA-7B, max sequence length 1024, about 100k samples (p.2, p.5). The text says "For data generation, we utilize the LLaMA-7B model" (p.5) without saying a different generator was used for 13B/30B, so the 13B and 30B students appear to train on 7B-generated text. Not stated explicitly either way.
- **PTQ baselines:** calibration dataset, sample count and sequence length for GPTQ and SmoothQuant are **not stated anywhere** in the PDF. Nor are GPTQ block size/damping, SmoothQuant alpha, or the RTN granularity.
- **Data sensitivity, Table 3 (p.8), W4A6 7B, C4 ppl / Wiki2 ppl / BoolQ / zero-shot avg:**
  - Pretrained: 7.2 / 10.7 / 76.8 / 66.2
  - wiki2: 10.1 / 5.5 / 46.9 / 58.1
  - wiki103: 9.6 / 5.2 / 45.9 / 58.5
  - c4: 7.8 / 11.3 / 61.7 / 61.5
  - Generated data1 (top-1 always): 8.0 / 11.4 / 60.0 / 60.6
  - Generated data2 (sampled): 7.7 / 11.5 / 70.9 / 62.9
  - Generated data3 (top-1 for first 3~5 tokens, then sampled): 7.7 / 10.8 / 72.9 / 63.1
- Reading: training on WikiText drives Wiki2 perplexity to about half the full-precision value (5.5 and 5.2 vs 10.7) while C4 perplexity and zero-shot accuracy get worse. This is direct evidence that same-distribution calibration/eval inflates WikiText2 perplexity. BoolQ is the most data-sensitive task (45.9 to 72.9). The paper's stated conclusion (p.7): WikiText overfits, C4 transfers on perplexity but is poor zero-shot, sampled self-generated data generalizes best.
- No ablation on the number of generated samples, the sequence length, the generator model size, or seeds. Sample count is fixed at 100k; no variance is reported.

## 2 / 3 / 4-bit behaviour

- **No 2-bit or 3-bit results of any kind.** The lowest weight precision tested is 4 bits. The lowest activation precision is 4 bits (Table 6 only) and the lowest KV precision is 4 bits.
- **W4 with A16, KV16 (weight-only, the PTQ-comparable setting):** LLM-QAT's advantage is small and not uniform. Zero-shot avg: 7B 64.4 vs RTN 63.0 vs GPTQ 60.9; 13B 66.7 vs GPTQ 67.1 (GPTQ wins); 30B 70.1 vs RTN 70.1 vs GPTQ 70.3 (GPTQ wins) (Table 1 rows 14-16, 39-41, 64-66). Perplexity: 30B C4 GPTQ 6.2 vs QAT 6.5 (Table 2 row 15-16).
- **GPTQ below RTN on 7B at W4:** 60.9 vs 63.0 zero-shot, and Wiki2 17.4 vs 14.4 (C4 8.4 vs 8.5). The paper does not comment on this.
- **4-bit KV cache is where PTQ collapses:** 8-8-4 RTN 47.4 / 53.2 / 49.6 and SQ 53.5 / 56.3 / 50.7 across 7B/13B/30B, vs QAT 61.6 / 65.4 / 69.7.
- **A6:** QAT 63.1 / 65.5 / 69.4 at 4-6-16; RTN on 30B falls to 45.8.
- **A4 fails:** QAT alone at 4-4-16 gives 37.6, below PTQ SmoothQuant at 46.6; QAT+SQ reaches 49.2 against 66.2 full precision (Table 6). Stated as a limitation (p.7, p.9).
- **8 bits:** all methods within about 1 point of full precision; the paper says PTQ is sufficient here (p.7).

## Cross-layer / cross-block error and propagation

Nothing explicit: no layer-wise error measurements, no propagation analysis, no block-wise objective. The method is end-to-end and matches only output logits, so cross-layer compensation is implicit. Two relevant data points:

- **Matching intermediate features hurts (Table 5, p.9).** Adding hidden-state distillation to logits takes the zero-shot average from 63.1 to 34.9 and C4 perplexity from 7.7 to 22.3; adding attention distillation gives 61.1. The paper reports this as an observation ("actually hampers the performance", p.8) with no explanation, and does not give loss weights for the extra terms, so a mis-scaled loss cannot be ruled out. This is in tension with layer/block-wise reconstruction PTQ, which matches intermediate outputs by design; the paper does not draw that connection.
- **Perplexity and task accuracy disagree at 30B with KV4.** 30B 4-8-4 RTN has C4 / Wiki2 perplexity 8.2 / 8.9 (close to 6.0 / 7.0) yet zero-shot 42.5 and MMLU 25.9; 30B 8-8-4 SmoothQuant has 6.7 / 7.5 yet zero-shot 50.7 (Tables 2, 1, 7). The paper does not discuss this. It could be an evaluation-path difference in how the KV cache is exercised, but that is my speculation.

## Compute cost

"All of our experiments are conducted using a single 8-gpu training node" (p.2). Batch size 1 per GPU, lr 2e-5, cosine decay, AdamW with zero weight decay (p.5). **Not reported:** GPU type, wall-clock time, number of steps or epochs, data-generation cost, memory for holding teacher and student of the 30B model.

## Hidden assumptions and implementation tricks

- MinMax without clipping relies on per-channel weight and per-token activation scales. Per-token dynamic activation scales are computed at run time, which the paper does not cost out; it concedes that 6-bit activations and 4-bit weights lack hardware support (p.7, p.9).
- The symmetric choice is tied to LLaMA's gated linear unit; the paper warns it "may not hold true" for models with GeLU (p.8). In Table 4 asymmetric is equal or slightly better on perplexity (7.3 / 10.4 vs 7.4 / 10.9), so "symmetric is best" rests on a 0.1-point zero-shot difference.
- KV quantization differs between training and inference: training quantizes the whole key/value tensors, inference quantizes each new key/value and stores its scale (p.4).
- Clipping-based quantizers start at perplexity > 10000 (p.4), which is the stated reason for rejecting them; no attempt at better clipping initialization is reported.
- First token is drawn at random from the vocabulary; the first 3~5 tokens are greedy (p.3). The exact count is not pinned down.
- Reported sizes count weights only.

## Findings buried in appendices

- Table 7: at 7B 4-8-4, LLM-QAT's MMLU is 25.5, the same as SmoothQuant (25.5) and RTN (25.2), all near four-way chance, even though TriviaQA recovers to 42.6. At 8-8-8 and 8-8-16 on 7B, LLM-QAT is below RTN on MMLU (34.4 vs 36.1; 33.8 vs 36.1). At 30B 4-8-8, RTN beats QAT on TriviaQA (66.8 vs 65.9).
- Table 8: KV cache at 32k tokens is 8 GB (7B) to 24.38 GB (30B) in fp16, comparable to or larger than the W4 model sizes.
- Appendix text has benchmark-description slips: WinoGrande is described as "273 expert-crafted" problems and WikiText2 as "over 100 million tokens" (p.14). These read like descriptions of other datasets [FROM MEMORY: WSC and WikiText-103]; they do not affect results.

## Internal inconsistencies

- Full-precision 7B Wiki2 perplexity is 10.4 in Tables 2 and 5 but 10.7 in Tables 3 and 4.
- Table 4 rows 5 and 9 are the same configuration reported twice.
- Table 7 row numbering repeats "23" for LLaMA-30B.
- Abstract says "down to 4-bits"; intro says activations were quantized to 6 bits "surpassing what was possible with existing methods", while Table 6 shows A4 does not work.

## Contradictions with other work stated by the paper

- Against clipping/learned-step quantizers that are standard for small transformers (StatsQ, LSQ; Shen et al. 2020a, Zhang et al. 2020): for LLMs they are worse than plain MinMax (Table 4, p.8).
- Against the claim that PTQ suffices for LLMs: fine at 8 bits, "break down at lower bit precision" (abstract).
- Against using attention/hidden-state distillation, which the authors' own earlier binarization work relied on [FROM MEMORY: BiT]; here it hurts (Table 5).
- SmoothQuant rescaling helps QAT at W4A4 but hurts at W4A8 (63.6 vs 64.4, Table 6, p.8).

## Limitations and open questions

- Stated (p.9): no hardware implementation; 4-bit activations unsolved; multi-stage (instruction-tuned / RL) models left to future work.
- Not stated but visible: no sub-4-bit weights; no stronger weight-only PTQ baselines beyond GPTQ; PTQ baseline settings undocumented, so the baseline numbers are hard to reproduce; no seeds or variance; ablations only on 7B; 65B mentioned in the intro but not run; no sensitivity to the 100k sample count or to the generator model; training cost unreported.
- Open: why hidden-state matching is so destructive here; why GPTQ underperforms RTN on 7B at W4; why 30B perplexity survives KV4 under RTN while task accuracy does not.
