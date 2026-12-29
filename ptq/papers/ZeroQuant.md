# ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers

- **Source file**: `ptq/inbox/pdf/ZeroQuant.pdf`; read via page-marked text `ptq/inbox/text/ZeroQuant.txt`
- **Title on p.1**: "ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers" (matches filename)
- **Authors (p.1)**: Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li, Yuxiong He
- **Affiliation (p.1)**: Microsoft (DeepSpeed team, Acknowledgments p.11)
- **arXiv id / date (p.1 stamp)**: arXiv:2206.01861v1 [cs.CL], 4 Jun 2022. No venue printed in the PDF. [FROM MEMORY] published at NeurIPS 2022.
- **Code (p.1 footnote)**: to be released as part of https://github.com/microsoft/DeepSpeed

## Read coverage

All 24 PDF pages read from the text extraction: main text pp.1-11, references pp.12-16, Appendices A-H pp.17-24 (A background, B experimental details, C BERT PTQ challenge, D system optimisation, E tuned BERT results, F QAT on BERT-large, G limitations, H full zero-shot tables H.1-H.4). Figures were read only as extracted axis labels and captions (Fig. 1, Fig. 2, Fig. A.1, Fig. C.1); the plotted curves themselves were not seen. Tables are extracted one cell per line; I re-aligned them by column order. Known extraction problems are listed under "Extraction caveats".

## Core problem

PTQ for large Transformers (BERT and GPT-3-style decoders up to 20B) that (a) keeps accuracy at INT8 weights + INT8 activations with zero calibration cost, (b) reaches a mixed INT4 (FFC weights) / INT8 (MHSA weights) scheme at low cost and without the original training data, and (c) delivers real latency gains, i.e. no quantize/dequantize overhead (pp.1-2). The claimed gap in prior work: no PTQ on billion-scale GPT-style models, no ultra-low-bit PTQ, and no efficient backend for fine-grained schemes (p.3, p.10).

Diagnosis (Section 3, pp.3-4; Appendix C, p.19):
- Token-wise activation range varies a lot. In GPT-3-350M the last layer has max range about 35 and min about 8 (Fig. 1 left, p.3; text p.4). A single static range starves small-range tokens.
- Row-wise weight range of the attention output matrix $W_o$ differs by about 10x between rows (Fig. 1 right, p.3; text p.4). At INT4 (16 levels) a 10x smaller row gets only 2 or 3 levels.
- Naive PTQ, GPT-3-350M (Table 1, p.4): Ave. 19 tasks / Wikitext-2 PPL: W16A16 38.9 / 21.5; W8A16 38.5 / 22.1; W16A8 37.8 / 24.6; W8A8 37.8 / 26.2; W4/8A16 28.9 / 1.76e5. Activation quantization is the main INT8 loss; generation (PPL) is more sensitive than accuracy tasks.
- Naive PTQ, BERT-base (Table C.1, p.19): W16A16 83.95; W8A16 83.87; W16A8 81.93; W8A8 82.16; W4/8A16 33.11.

## Mathematics

Quantizer (Eq. 2, p.17), uniform symmetric scalar:

$$x_{\text{quantize}} = \operatorname{round}\!\Big(\operatorname{clamp}\big(\tfrac{x}{S},\,-2^{\text{bit}-1},\,2^{\text{bit}-1}-1\big)\Big)$$

with $S=\max(|x|)$ for weights as printed. Note: as printed, $x/S\in[-1,1]$, so the clamp to $\pm 2^{\text{bit}-1}$ would be vacuous; the intended scale is presumably $S=\max|x|/(2^{\text{bit}-1}-1)$ [my reading, not in the PDF].

Group-wise weight quantization (Section 4.1, p.4): $W\in\mathbb{R}^{n\times m}$ is partitioned into $g$ groups, each with its own scale, so

$$\hat W_{[i]} = S_i\cdot\operatorname{round}\!\big(\operatorname{clamp}(W_{[i]}/S_i)\big),\quad S_i \propto \max|W_{[i]}|,\; i=1..g.$$

The PDF gives no formula for the partition; from Fig. 1 (right) and Appendix D ("each row and column of the output", p.20) the groups are along the output dimension (rows). Group count is chosen for hardware (WMMA tiling on Ampere, p.4): 48 for BERT-base, 64 for BERT-large, 64 for GPT-3-350M, 128 for GPT-3-1.3B (Appendix B.2, p.18). Q-BERT's 128 groups on BERT-base is called hard to accelerate (Table 2 caption, p.6).

Token-wise dynamic activation quantization (Section 4.1, p.5): for hidden state $X\in\mathbb{R}^{T\times d}$, each token row $t$ gets its own range computed at inference, $S_t\propto\max_j|X_{t,j}|$ (min/max per token). No calibration is needed, hence "cost 0".

Why the error falls (derivation, mine): for a uniform quantizer with step $\Delta_t = 2\max_j|X_{t,j}|/(2^b-1)$ the rounding error variance is about $\Delta_t^2/12$. With one static range $R=\max_t\max_j|X_{t,j}|$ every token has error $\propto R^2$; per-token ranges give $\propto R_t^2$. With $R\approx35$ and $R_t\approx8$ (p.4), the small-range token's noise power drops by about $(35/8)^2\approx19$x. Same argument for weight rows with the 10x range spread: about 100x lower noise power on small rows.

Fused dequantization (Appendix D, p.20): the INT32 GeMM accumulation is rescaled in a custom epilogue, per output row and column,

$$Y_{t,i} \approx S^{a}_{t}\,S^{w}_{i}\sum_j \hat X_{t,j}\,\hat W_{i,j}$$

and written back as FP16. This only factors because the activation scale is per token (row of the output) and the weight scale is per output group (column of the output); per-input-channel scales would not factor. This is the hardware constraint behind the granularity choice.

LKD loss (Eq. 1, p.5), for block $k$ of $N$:

$$\mathcal{L}_{\text{LKD},k} = \operatorname{MSE}\big(L_k\circ L_{k-1}\circ\cdots\circ L_1(X)\;-\;\hat L_k\circ L_{k-1}\circ\cdots\circ L_1(X)\big)$$

Key point: as printed, the input to both teacher $L_k$ and student $\hat L_k$ is produced by the **unquantized** blocks $L_1..L_{k-1}$. KL may replace MSE (p.5). No labels are used.

## Algorithm (pseudocode)

```
ZeroQuant (no training, no calibration):
  for each weight matrix W in every transformer block:
      split W into g groups (g = 48/64/128, hardware-tiled)
      S_i = max|W_i|;  W_i <- quant(W_i, S_i, bits)     # bits = 8 (MHSA), 4 or 8 (FFC)
  at inference, for each GeMM input X (T tokens):
      S_t = range of token t (computed on the fly, fused into LN/GeLU/bias-add kernel)
      X_t <- quant(X_t, S_t, 8)
      Y = INT8 GeMM(X, W); dequant by S_t * S_i in the GeMM epilogue -> FP16

ZeroQuant-LKD (W4/8 schemes):
  h <- embeddings(X)                       # X: original, Wikipedia, or random token ids
  for k = 1..N:
      teacher_out = L_k(h)                 # FP block
      student = quantized copy of L_k
      for it in 1..iters:                  # 100 (BERT-base), 400 (BERT-large), 1600 (GPT-3)
          loss = MSE(teacher_out, student(h)); update student only (lr 5e-6)
      h <- L_k(h)                          # per Eq. 1: propagate with the FP block
```

The optimizer, the gradient estimator through rounding (STE or other), whether batches are fresh per block, and whether the loop is block-outer or iteration-outer are **not stated** in the PDF.

## Empirical numbers

Notation (p.7): WxAy; W4/8 = MHSA weights INT8, FFC weights INT4; A8/16 = FP16 activation for the $W_{q/k/v}$ GeMMs, INT8 elsewhere.

**BERT-base, GLUE dev, average / avg time per task (Table 2, p.6)**
| Setting | Ave. | Time (s) |
|---|---|---|
| W16A16 baseline | 83.95 | N/A |
| W8A8 QAT (internal) | 83.37 | 2900 |
| W8A8 PTQ | 77.41 | 6 |
| W8A8/16 [6] PTQ (Bondarenko et al.) | 82.46 | Unknown |
| W8A8 ZeroQuant | 83.75 | 0 |
| W4/8A16 PTQ | 33.11 | 6 |
| W4/8A16 ZeroQuant | 81.65 | 0 |
| W4/8A16 ZeroQuant-LKD | 82.35 | 31 |
| W4/8A8 ZeroQuant | 81.55 | 0 |
| W4/8A8 ZeroQuant-LKD | 82.71 | 31 |

Tuned LKD reaches 83.22 at W4/8A8 and 83.26 at W4/8A32 (Table E.1, p.21). "93.5x cheaper than INT8 QAT" = 2900/31 (p.7).

**BERT-large, GLUE dev (Table 3, p.8)**: baseline 85.03; W8A8 QAT 82.78 (7181 s); W8A8 PTQ 73.54 (31 s); W8A8 ZeroQuant 84.81 (0); W4/8A16 PTQ 35.73; W4/8A16 ZeroQuant 81.23; W4/8A16 LKD 81.85 (550 s); W4/8A8 ZeroQuant 81.06; W4/8A8 LKD 81.62 (550 s). RTE collapses under W4/8: 74.01 FP -> 48.01 / 51.62 / 47.65 / 49.82 (Table 3, p.8); tuning does not fix it (52.35 and 50.54, Table E.2, p.21). QAT W8A8 also loses RTE (61.37).

**GPT-3-350M, zero-shot (Table 4, p.8; full Table H.1, p.22)**
| Setting | Lambada | Ave. 19 | Wikitext-2 PPL | Time |
|---|---|---|---|---|
| W16A16 | 49.3 | 38.9 | 21.5 | N/A |
| W8A8 PTQ | 42.6 | 37.8 | 26.2 | 7 min |
| W8A8 ZeroQuant | 51.0 | 38.7 | 21.7 | 0 |
| W4/8A16 PTQ | 0.00 | 28.9 | 1.76e5 | 7 min |
| W4/8A16 ZeroQuant | 10.1 | 33.5 | 88.6 | 0 |
| W4/8A16 ZeroQuant-LKD | 39.8 | 37.0 | 30.6 | 1.1 h |
| W4/8A8 ZeroQuant | 10.5 | 33.4 | 92.1 | 0 |
| W4/8A8 ZeroQuant-LKD | 37.4 | 36.6 | 31.1 | 1.1 h |

**GPT-3-1.3B (Table 5, p.9; full Table H.2, p.23)**: W16A16 42.4 / PPL 15.3; W8A8 PTQ 40.5 / 18.9 (13 min); W8A8 ZeroQuant 42.3 / 15.7; W4/8A16 PTQ 29.0 / 1.35e5; W4/8A16 ZeroQuant 39.38 / 21.9; W4/8A16 LKD 41.5 / 17.6 (3 h); W4/8A8 ZeroQuant 39.24 / 24.1; W4/8A8 LKD 39.90 / 18.2 (3 h). The larger model is much more robust to INT4 FFC weights without LKD (PPL 21.9 vs 88.6 at 350M).

**GPT-J-6B, W8A8 (Table 7, p.10)**: PPL PTB 20.47 -> 20.97; Wikitext-2 10.35 -> 10.51; Wikitext-103 10.35 -> 10.52; latency 29.13 ms -> 7.94 ms (3.67x).

**GPT-NeoX-20B (Table 8, p.10; Table H.4, p.24)**: full W8A8 "significantly decreases" accuracy (no number given, p.9). With FP16 input activation to self-attention (W8A8/16): Ave. 19 tasks 50.5 -> 50.4 (50.45 -> 50.38 in H.4); latency 2x65 ms -> 1x25 ms (5.2x). No perplexity is reported for 20B.

**Ablation, BERT-large W4/8A8 (Table 9, p.10; text p.9)**: neither 35.85; + group-wise 66.52; + token-wise 81.06 (+14.54); + LKD 81.62 (+0.56).

**Latency (Table 6, p.9)**: W8A8 vs W16A16 on one 40G A100. BERT-base 2.27x-5.19x; BERT-large 2.47x-5.01x (p.8). E.g. BERT-base seq 128, BS 1: 2.45 ms -> 1.08 ms; largest batch: 67.08 ms -> 12.92 ms. GPT-3-350M / 1.3B: 4.16x / 4.06x on generating the first 50 tokens (p.8).

## Calibration setup and calibration sensitivity

- **ZeroQuant itself uses no calibration data**: weight scales from the weights, activation scales per token at run time (p.5, p.7).
- **Baseline static PTQ (Appendix B.1, p.18)**: BERT: batch 32, seq len 128, 100 iterations, momentum 0.95 running min/max ($x_{\max}=0.95x_{\max}+0.05\max(x_{\text{cur}})$). GPT-3-style: same momentum method, batch 8, seq len 2048 (iteration count not restated).
- **LKD data (Appendix B.2, p.18)**: BERT-base 100 iterations x batch 32 x seq 128 (3,200 sequences if batches are distinct, my arithmetic); BERT-large 400 iterations; GPT-3-350M and 1.3B 1600 iterations x batch 8 x seq 2048 (12,800 sequences, about 26.2M tokens, my arithmetic). Learning rate 5e-6 fixed everywhere. Single 40G A100.
- **Calibration-source sensitivity (Section 5.6, Table 10, p.10; Table H.3, p.23)**, GPT-3-350M W4/8A8:

| LKD data | Lambada | Ave. 19 | Wikitext-2 PPL |
|---|---|---|---|
| none (ZeroQuant) | 10.5 | 33.4 | 92.1 |
| Random token ids | 26.1 | 34.5 | 40.6 |
| Wikipedia (HF) | 33.9 | 36.2 | 30.4 |
| Original (PILE) | 37.4 | 36.6 | 31.1 |

  Random integers as token ids recover most of the PPL gap (92.1 -> 40.6). Wikipedia gives slightly better Wikitext-2 PPL than the original data (30.4 vs 31.1) but lower Lambada (33.9 vs 37.4) and BoolQ (52.6 vs 61.9, H.3); the Wikitext-2 edge may be a domain-match effect [my reading]. Random data hurts BoolQ most (47.8, H.3).
- **Not studied**: number of calibration samples, sequence length, seeds, or variance across calibration draws. All results appear to be single runs; no error bars.
- **Hyperparameter sensitivity (Appendix E, p.21)**: grid lr {1e-6, 2e-6, 5e-6, 1e-5} x iterations {0, 50, 100, 200, 400, 800, 1600}; best-of-grid on the dev set lifts BERT-base W4/8A8 from 82.71 to 83.22 and BERT-large from 81.62 to 81.88. Selection is on the evaluation set.

## 2 / 3 / 4-bit behaviour

- **No 2-bit or 3-bit experiments.** INT2 appears only in related work (p.2-3).
- **No uniform W4 result.** "INT4" always means FFC weights only, with MHSA weights at INT8. The claimed 3x footprint reduction vs FP16 (p.1) follows from that mix.
- 4-bit FFC is the regime where group-wise scales alone are insufficient on the small decoder: GPT-3-350M PPL 21.5 -> 88.6 (ZeroQuant) -> 30.6 (LKD), still 9.1 PPL above FP (Table 4, p.8). At 1.3B: 15.3 -> 21.9 -> 17.6 (Table 5, p.9).
- Activation bits barely matter once weights are W4/8: A16 vs A8 changes Ave. by 0.1 (ZeroQuant) at 350M. Exception: 1.3B with LKD, 41.5 (A16) vs 39.90 (A8), Lambada 59.4 vs 48.7 (Table 5, p.9).

## Cross-layer / cross-block error interaction

- LKD is strictly block-local. Per Eq. 1 (p.5) the student block is fed the **full-precision** prefix output, so it never sees the accumulated quantization error of earlier quantized blocks. The paper presents this as a memory advantage (same $L_1..L_{k-1}$ serves teacher and student) and does not discuss error propagation or compare against feeding quantized-prefix inputs.
- The authors' own explanation of why random data works: LKD "does not optimize the end-to-end pipeline" and only learns per-layer dependency from the teacher (p.10).
- No per-layer sensitivity table, no measurement of error growth with depth. Fig. 1 / Fig. C.1 show per-layer ranges only.
- One cross-scale observation: at 20B the input activation of self-attention ($W_{q/k/v}$ GeMM inputs) becomes the sensitive point and is kept in FP16; found by reverting quantization matrix by matrix; stated as an unverified conjecture about extra-large models (p.9, Appendix G p.21).
- Residual gap after LKD on generation (30.6 vs 21.5 PPL at 350M) is consistent with unaddressed accumulated error, but the paper does not make that claim [my reading].

## Compute cost

- ZeroQuant W8A8: 0 s (no calibration) vs static PTQ 6 s (BERT-base), 31 s (BERT-large), 7 min (350M), 13 min (1.3B) (Tables 2-5).
- LKD: 31 s per GLUE task BERT-base, 550 s BERT-large (13x cheaper than QAT 7181 s; QAT with its 4-lr tuning would be 4 x 7181 s, Appendix F p.21); 1.1 h for GPT-3-350M and 3 h for 1.3B on one A100 (Tables 4-5), stated as 0.027% and 0.02% of pretraining (128 A100s for 32 h and 120 h; pp.8, 18).
- Tuning grid: 36 GPU-hours BERT-base, 128 GPU-hours BERT-large (8x A100; p.21).
- Memory: only one extra block plus its optimizer state on the GPU (p.5).

## Hidden assumptions and implementation tricks

- Activation quantization is **dynamic** (per token, at run time). The "zero cost" result therefore depends on the custom backend; it is not static PTQ, and comparisons to static-range baselines mix two different deployment models.
- Only transformer blocks are quantized; embeddings and the final classifier are left alone (Appendix A.1, p.17).
- Intermediate results stay FP16: INT8 GeMM output is dequantized to FP16 for GeLU/LN (p.5, p.20). Not integer-only.
- Baseline is FP16 (W16A16), labelled W32A32 in appendix tables.
- GPT-3-style models are the authors' own PILE-pretrained 350M and 1.3B models (Megatron-DeepSpeed), not public checkpoints (p.18); "original data" therefore means PILE.
- BERT-large uses the lower-case tokenizer, not the cased one of the original paper (p.18). WNLI excluded.
- Group count is a hardware-tiling choice, not an accuracy-tuned one; no ablation over $g$.
- Backend: CUTLASS INT8 GeMM with per-shape schedules chosen by the CUTLASS profiler; quantization fused with bias-add/GeLU/LayerNorm; dequantization fused in the GeMM epilogue with scales pre-read; CUDA Graph to cut kernel-launch overhead (also enabled for the FP16 baseline) (pp.6, 19-20).
- Latency is reported for W8A8 only; no latency for the W4/8 scheme, whose benefit is stated as memory (3x) only.

## Findings buried in appendices

- Appendix E: tuned LKD at W8A8 slightly exceeds the FP baseline on BERT (84.07 vs 83.95 base; 85.30 vs 85.03 large), from best-of-grid on dev.
- Appendix F: QAT on BERT-large could not be made to work on RTE even with four learning rates; reported QAT numbers are the best single run.
- Appendix G: limitations stated by the authors: NLP only, verified only up to 20B, the 20B self-attention input sensitivity is unverified elsewhere.
- Table H.1/H.2: W4/8A32 PTQ gets WSC 63.5 vs 36.5 FP, and ANLI/ARC-Challenge near or above FP, i.e. a collapsed model scores at or above the baseline on several near-chance tasks. The 19-task average is therefore a weak signal; Lambada, ReCoRD and Wikitext-2 PPL carry the information.
- Table H.1: LKD hurts open-ended QA: TriviaQA 3.00 FP -> 0.23 and WebQs 1.43 -> 0.049 at W4/8A8.
- Table H.4: GPT-NeoX-20B WSC drops 50.0 -> 44.2 while the average is flat.

## Contradictions stated by the paper, and internal inconsistencies

Stated disagreements with prior work:
- Versus Bondarenko et al. [6] (p.2, p.7): they need mixed INT8/FP16 activations on BERT-base and reach 82.46; ZeroQuant claims 83.75 with all-INT8 activations (+1.29). But on GPT-NeoX-20B ZeroQuant itself falls back to FP16 for the self-attention input (p.9), which is the same kind of remedy.
- Versus Q-BERT [56] (p.4): group-wise quantization was QAT-only there and with 128 groups not hardware-friendly.
- Versus GOBO [75] (p.3): outliers in FP32 with non-uniform codes cannot be accelerated on commodity hardware.
- Agreement with [6] that INT8 loss on BERT comes mainly from activations (Appendix C, p.19).

Internal inconsistencies I found:
1. LKD cost for GPT-3-350M: text says "3.1 hours" (p.8), Table 4 says 1.1 hours (p.8). 0.027% of 128 x 32 GPU-hours is about 1.1 h, so the table is consistent and the text looks like a typo.
2. Appendix C text says sole INT8 activation drops accuracy "from 84.06 to 79.61" (p.19); Table C.1 shows 83.95 -> 81.93.
3. BERT-base W8A8 PTQ: Table 2 (p.6) gives Ave. 77.41 (RTE 48.38, MRPC 75.49/79.67); Table C.1 (p.19) gives 82.16 (RTE 70.76, MRPC 84.31/89.51). CoLA also differs (56.06 vs 58.74) while MNLI is identical. Two different runs or settings under the same label; the weaker one is used as the baseline in the main table.
4. BERT-base W4/8A8 LKD QQP accuracy: 89.16 in Table 2 vs 89.32 in Table E.1.
5. GPT-3-350M W8A8 PTQ Lambada: 42.6 (Tables 1, 4) vs 42.9 (Table H.1).
6. Tables E.1/E.2 label the W8A8 row "ZeroQuant-LKD No Tuning" but its numbers equal the W8A8 ZeroQuant (no LKD) rows of Tables 2/3.
7. Table 9 caption says "GP" while the column header is "GQ".
8. Appendix D writes "GELY" for GeLU; Table B.1 says "Matthews Correction".

## Extraction caveats

- Table 9 (p.10): the check/cross marks for GQ/TQ/LKD did not extract; row identity is taken from the text on p.9 (35.85 none, 66.52 +GQ, 81.06 +GQ+TQ, 81.62 +GQ+TQ+LKD).
- Table 6 (p.9): the batch-size header extracts as "1 2 4 8 16 16 64 128" for both sequence lengths; the sixth column is presumably 32 but I cannot confirm from the text. The seq-256 block for BERT-base reads 3.13 / 4.05 / 5.70 / 10.55 / 19.27 / 36.69 / 71.75 / 140.0 ms FP16.
- Tables H.1/H.2: column headers are flattened; I assigned columns by order and cross-checked against Tables 1, 4, 5 (they agree except item 5 above).
- Figures: only axis labels and captions were available.

## Limitations and open questions

- No sub-4-bit results and no uniform 4-bit result; the INT4 claim covers FFC weights only.
- Dynamic per-token activation scales need a custom kernel stack; portability to other runtimes is not shown.
- LKD ignores accumulated upstream error by construction. Would feeding the quantized-prefix output to the student close the remaining PPL gap (30.6 vs 21.5 at 350M)?
- No study of calibration set size, sequence length, or seed variance; single runs throughout.
- Why does random-token LKD work so well, and why does it specifically damage BoolQ and open-ended QA?
- The 20B self-attention input sensitivity is unexplained; no PPL at 20B; W4/8 was not attempted at 6B or 20B.
- Missing training details: optimizer, gradient through rounding, data reuse across blocks.
- Evaluation average includes many near-chance tasks where collapsed models match the baseline.
- Models are in-house GPT-3-style checkpoints, limiting direct comparison with later LLM PTQ work on public models.
