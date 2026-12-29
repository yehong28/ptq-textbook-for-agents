# "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization

- **Authors (p.1):** Eldar Kurtic (1,2), Alexandre Marques (1), Shubhra Pandit (1), Mark Kurtz (1), Dan Alistarh (1,2)
- **Affiliations (p.1):** 1 Red Hat AI; 2 Institute of Science and Technology Austria
- **arXiv id / date as printed (p.1 footer):** arXiv:2411.02355v4 [cs.LG], 26 May 2026. No venue is printed in the extracted text.
- **Source file:** `ptq/inbox/pdf/BF16Tradeoffs.pdf`; read via `ptq/inbox/text/BF16Tradeoffs.txt` (page-marked text).
- **Title check:** matches the filename.

## Read coverage

- 14 PDF pages, all read in full from the page-marked text: main text pp.1-9, Limitations and Acknowledgements p.10, references pp.10-13, Appendix A (A.1-A.4, Tables 7-13, Figures 5-6) pp.13-14.
- Not readable from text: the graphical content of Figures 1-6. Figure 1 bar labels were extracted as numbers but the bar-to-format mapping is ambiguous (see below). Figures 2, 3, 4, 5, 6 yielded only axis ticks and legends, no data values.
- Tables 1-13 extracted as one-cell-per-line but in consistent order; I reconstructed rows by column order. Tables 5 and 6 have some merged cells (e.g. "1,395 25.0 180"); values below are my reading of those and should be checked against the PDF before citing.

## Core problem

An empirical study, not a new method. Question posed on p.1: what are the practical accuracy-performance trade-offs of the quantization formats that have efficient kernel support in vLLM? Formats: W8A8-FP (FP8), W8A8-INT (INT8), W4A16-INT (INT4). Models: Llama-3.1-Instruct 8B, 70B, 405B, plus DeepSeek-R1-Distill models (Sec. 4.3). Claims "over 500,000 evaluations" (abstract, p.1). Inference benchmarked with vLLM 0.6.4.post1 on A6000, A100, H100 in seven use cases (p.1).

Relevance to the sprint: no 2-bit or 3-bit results at all, no cross-layer error analysis. Its value is (a) calibration-data sensitivity statements for GPTQ, (b) GPTQ vs AWQ at 4 bits on open-ended tasks, (c) a strong tuned 4-bit / 8-bit baseline.

## Mathematics

Only one equation in the paper (Eq. 1, p.2), group-wise round-to-nearest for a group of g consecutive weights $x \in \mathbb{R}^g$:

$$Q(x,b) = \mathrm{rnd}\!\left(\frac{x-\min(x)}{\max(x)-\min(x)}\,(2^b-1)\right) = \mathrm{rnd}\!\left(\frac{x - z(x)}{s(x)}\right)$$

with zero point $z(x)=\min(x)$ and scale $s(x) = (\max(x)-\min(x))/(2^b-1)$ (min-max normalization). Derivation is immediate: divide $x - z$ by $s$ and the factor $(2^b-1)$ moves to the numerator. Dequantization $\hat{x} = s\,Q + z$ is not printed in the paper [FROM MEMORY: standard].

Note this is the asymmetric min-max form, while the schemes actually used are described as symmetric per-output-channel (FP8, INT8, p.4) and "MSE-optimal clipping" in 128-element groups (INT4, p.4). The paper gives no formula for the MSE clipping search, for GPTQ, or for SmoothQuant.

[FROM MEMORY] MSE-optimal clipping usually means a grid search over a shrink factor $\alpha \in (0,1]$ on the range, picking $\arg\min_\alpha \|x - \hat{x}_\alpha\|_p$; GPTQ minimizes $\|WX - \hat{W}X\|_F^2$ per layer with Hessian $H = 2XX^\top$ and column-wise error feedback through the Cholesky factor of $H^{-1}$. None of that is in this PDF.

Recovery metric: "Recovery %" in Tables 2-4 is quantized average score divided by BF16 average score (e.g. Table 2, 8B W4A16: 73.11/74.06 = 98.72). The paper does not write this definition out; it is inferred from the numbers.

## Algorithm / recipe (pseudocode, from Sec. 3.2, p.4)

```
W8A8-FP:
  for each linear layer in transformer blocks:
    weights  <- RTN, symmetric, per-output-channel, FP8
    activations <- dynamic per-token quantization at runtime
  no calibration data

W8A8-INT:
  if model is 70B: apply SmoothQuant first (move activation range into weights)
  weights  <- GPTQ, symmetric, per-output-channel, INT8
  activations <- dynamic per-token quantization, INT8
  calibration: random tokens at 8B; Platypus data (Lee et al., 2023) for larger models

W4A16-INT:
  weights <- GPTQ with MSE-optimal clipping, group size 128, INT4
  activations stay 16-bit
  calibration: OpenPlatypus data (random tokens degrade accuracy here)

tuning protocol (Sec. 4.1, p.4): tune quantization hyperparameters on Open LLM
Leaderboard V1, validate on V2.
```

Finding 2 on p.2 phrases the INT8 recipe as "dynamic activation quantization or SmoothQuant" paired with GPTQ.

## Calibration setup and sensitivity

What the PDF states (all Sec. 3.2, p.4):

- FP8 needs no calibration data.
- INT8: "random tokens suffice at 8B, but larger models require higher-quality calibration data", for which they use Lee et al. (2023) (Platypus).
- INT4: "random token calibration degrades accuracy, so we rely on OpenPlatypus data".
- GPTQ-vs-AWQ explanation, factor (2): they "use higher-quality calibration data than the C4 default".

What is NOT stated anywhere in the PDF: number of calibration samples, calibration sequence length, GPTQ dampening, block size, whether layers are quantized sequentially, AWQ calibration settings, SmoothQuant alpha. No ablation table isolates calibration data; the sensitivity claims above are assertions without numbers. So the paper is evidence of the direction of the effect (random tokens OK at 8 bits and small scale, harmful at 4 bits; C4 worse than instruction-style data), not its magnitude.

## Empirical numbers

### GPTQ vs AWQ at W4A16, group size 128 (Table 1, p.4)

| Model | Acad. avg | LB V1 | LB V2 | Real avg | Arena-Hard | HumanEval | MBPP |
|---|---|---|---|---|---|---|---|
| 8B BF16 | 50.84 | 74.06 | 27.62 | 53.7 | 25.8 | 67.3 | 68.1 |
| 8B GPTQ | 49.82 | 73.11 | 26.53 | 52.3 | 24.0 | 67.1 | 65.8 |
| 8B AWQ | 50.05 | 72.69 | 27.40 | 49.4 | 22.3 | 63.0 | 62.8 |
| 70B BF16 | 62.93 | 84.20 | 41.66 | 73.1 | 57.0 | 79.7 | 82.5 |
| 70B GPTQ | 62.18 | 83.77 | 40.58 | 73.1 | 57.0 | 80.5 | 81.9 |
| 70B AWQ | 62.53 | 83.96 | 41.09 | 72.3 | 56.7 | 79.4 | 80.8 |

Text (p.4): AWQ leads on academic by 0.23 and 0.35 points; GPTQ leads on real-world by 2.9 and 0.8 points. Per-task breakdown in Tables 8 (p.13), 12, 13 (p.14). In Table 13, AWQ at 8B beats GPTQ on IFEval (78.25 vs 76.30), GPQA (5.21 vs 4.04), MuSR (10.45 vs 6.33), MMLU-Pro (29.41 vs 28.81); GPTQ wins BBH (28.91 vs 27.20) and Math lvl 5 (14.80 vs 13.87).

### Leaderboard V1 (Table 2, p.5): Recovery % / average score

| Size | BF16 | W8A8-FP | W8A8-INT | W4A16-INT |
|---|---|---|---|---|
| 8B | 100.00 / 74.06 | 99.31 / 73.55 | 100.31 / 74.29 | 98.72 / 73.11 |
| 70B | 100.00 / 84.40 | 99.72 / 84.16 | 99.87 / 84.29 | 99.53 / 84.00 |
| 405B | 100.00 / 86.79 | 100.12 / 86.89 | 99.32 / 86.20 | 99.98 / 86.78 |

Text (p.5): lowest task recovery is TruthfulQA, 96.88% for W4A16 at 8B and about 98.5% for larger models (Table 10, p.14: 98.52 at 70B, 100.00 at 405B). Averages: 8-bit 99.75% recovery, W4A16 99.36%.

### Leaderboard V2 and real-world (Table 3, p.5)

| Size | Format | Recov. % | V2 avg | Arena-Hard | HumanEval | HumanEval+ | RULER |
|---|---|---|---|---|---|---|---|
| 8B | BF16 | 100.0 | 27.6 | 25.8 | 67.3 | 60.7 | 82.8 |
| 8B | W8A8-FP | 101.2 | 27.9 | 26.8 | 67.3 | 61.3 | 82.8 |
| 8B | W8A8-INT | 101.5 | 28.0 | 27.2 | 67.1 | 60.0 | 82.8 |
| 8B | W4A16-INT | 96.1 | 26.5 | 24.0 | 67.1 | 59.1 | 81.1 |
| 70B | BF16 | 100.0 | 41.7 | 57.0 | 79.7 | 74.8 | 83.3 |
| 70B | W8A8-FP | 100.0 | 41.7 | 57.7 | 80.0 | 75.0 | 83.0 |
| 70B | W8A8-INT | 97.3 | 40.5 | 57.0 | 78.7 | 74.0 | 82.5 |
| 70B | W4A16-INT | 97.4 | 40.6 | 56.3 | 80.5 | 74.2 | 82.2 |
| 405B | BF16 | 100.0 | 48.7 | 67.4 | 86.8 | 80.1 | - |
| 405B | W8A8-FP | 99.9 | 48.7 | 66.9 | 87.0 | 81.0 | - |
| 405B | W8A8-INT | 98.3 | 47.9 | 64.6 | 86.9 | 80.4 | - |
| 405B | W4A16-INT | 98.9 | 48.2 | 66.5 | 85.1 | 78.9 | - |

RULER at 405B was not run ("prohibitively expensive", Table 3 caption). Text (p.5): on tasks where BF16 scores above 40%, lowest recovery is 98.44% for FP8 (BBH, 70B) and 97.8% for INT8 (MMLU-Pro, 405B); W4A16 minimum is 98% (IFEval, 8B). Text (p.6): coding recovery 99.9% for 8-bit and 98.9% for 4-bit; RULER recovery at least 98%; Arena-Hard 95% CIs overlap for all configurations (Table 7, p.13).

Per-task V2 recoveries (Table 11, p.14) are very noisy where the baseline is near random: 8B GPQA recoveries 155.98 (FP8), 146.20 (INT8), 109.78 (INT4); 8B W4A16 MuSR 83.18, MMLU-Pro 93.63, Math lvl 5 94.39. Math lvl 5 is the consistent weak spot for INT8: 91.83 at 70B and 91.94 at 405B.

### Reasoning models, DeepSeek-R1-Distill (Table 4, p.7): Recovery % / average score

| Model | W8A8-FP | W8A8-INT | W4A16-INT | BF16 avg |
|---|---|---|---|---|
| Llama-8B | 100.6 / 63.3 | 99.6 / 62.7 | 97.2 / 61.1 | 62.9 |
| Llama-70B | 100.3 / 76.5 | 99.7 / 76.0 | 98.3 / 75.0 | 76.2 |
| Qwen-32B | 99.0 / 75.6 | 99.6 / 76.0 | 99.5 / 75.9 | 76.3 |
| Qwen-14B | 101.0 / 74.3 | 99.4 / 73.1 | 99.0 / 72.8 | 73.6 |
| Qwen-7B | 99.9 / 65.7 | 100.7 / 66.3 | 98.3 / 64.7 | 65.8 |
| Qwen-1.5B | 100.3 / 50.2 | 96.9 / 48.5 | 93.5 / 46.8 | 50.0 |

Protocol (p.6): AIME 2024, MATH-500, GPQA-Diamond via LightEval; temperature 0.6, top-p 0.95, 20 samples per query for pass@1. AIME24 standard deviations are large (e.g. 49.3 +/- 6.4 for Llama-8B BF16), larger than most BF16-to-INT4 gaps.

### Text similarity vs BF16 outputs (Figure 1, p.6; Sec. 4.4)

Text: 70B and 405B average ROUGE-1 0.7, ROUGE-L 0.56, BERTScore 0.93, STS 0.96; 8B ROUGE-1 0.62, ROUGE-L 0.46, BERTScore 0.92, STS 0.95. Greedy decoding on Arena-Hard prompts. Extracted bar labels (ROUGE-1, ROUGE-L, BERTScore, STS), three rows per model with the row-to-format mapping NOT recoverable from text: 405B: (0.74, 0.6, 0.94, 0.97), (0.68, 0.51, 0.92, 0.95), (0.7, 0.54, 0.93, 0.96); 70B: (0.75, 0.63, 0.95, 0.97), (0.7, 0.54, 0.93, 0.96), (0.67, 0.51, 0.92, 0.95); 8B: (0.66, 0.51, 0.93, 0.96), (0.63, 0.47, 0.92, 0.95), (0.58, 0.41, 0.9, 0.94).

### Inference performance

Use cases (p.7), prefill/decode tokens: code completion 256/1024; instruction following 256/128; summarization 4096/512; multi-turn chat 512/256; RAG 1024/128; docstring generation 768/128; code fixing 1024/1024.

Synchronous (Table 5, p.8), cost-reduction factor CR vs BF16:

| Size | GPU | BF16 #GPU | 8-bit: #GPU, CR | INT4: #GPU, CR |
|---|---|---|---|---|
| 8B | A6000 | 1 | INT8: 1, 1.54 | 1, 2.39 |
| 70B | A6000 | 4 | INT8: 2, 1.94 | 2, 2.96 |
| 70B | A100 | 2 | INT8: 1, 1.81 | 1, 2.67 |
| 70B | H100 | 2 | FP8: 1, 1.84 | 1, 2.11 |
| 405B | A100 | 16 | INT8: 8, 3.27 | 4, 6.38 |
| 405B | H100 | 16 | FP8: 8, 3.17 | 4, 5.15 |

Example latencies, code completion (s): 8B A6000 BF16 24.5, INT8 15.9, INT4 9.7; 405B A100 BF16 81.9, INT8 50.1, INT4 48.9. Text (pp.8-9): W4A16 gives 2-3x cost reduction and 1.5-2.5x latency improvement at 8B/70B, 5-7x cost reduction at 405B, and 405B on 4 GPUs instead of 16.

Asynchronous (Table 6, p.8), "Speedup" column vs BF16: 8B 1xA6000 INT8 1.38, INT4 1.08; 70B 4xA6000 INT8 1.91, INT4 1.92; 70B 4xA100 INT8 1.87, INT4 1.64; 70B 4xH100 FP8 1.77, INT4 1.55; 405B 16xA100 INT8 2.53, INT4 2.21; 405B 16xH100 FP8 3.04, INT4 3.09. Setups were tuned for peak BF16 performance and held fixed for quantized models (p.9). Figures 2 and 3 (p.9): W4A16 wins at low latency / low throughput, W8A8 at high throughput; the crossover depends on model, hardware and task (curves not extractable).

GPU prices (Table 9, p.13, USD/hour): 1xA6000 0.80, 2x 1.60, 4x 3.20; 8xA100 14.32; 1xH100 3.29, 2x 6.38, 4x 12.36, 8x 23.92. Smaller A100 counts priced proportionally.

## 2 / 3 / 4 bits

Only 4-bit weight-only (W4A16, group 128) is evaluated. There are no 2-bit or 3-bit experiments. The paper's stated reason for excluding the low-bit literature (QuIP, QuIP#, QTIP, AQLM, GPTVQ): those formats are "inefficient for batch sizes larger than 1" (p.2). Likewise W4A4 and W4A8 are dismissed as lacking robust framework support (p.2).

What it does say about 4 bits: degradation concentrates in the smallest models. Recovery at W4A16 is 96.1% on V2 for Llama-3.1-8B (Table 3), 97.2% for R1-Distill-Llama-8B and 93.5% for R1-Distill-Qwen-1.5B (Table 4), versus 98.9% (V2) and 99.98% (V1) at 405B.

## Cross-layer / cross-block error

Nothing. No per-layer error measurements, no propagation analysis, no sequential-vs-parallel calibration comparison. The only related observations are indirect:

- "for INT, quantizing activations is harder than quantizing weights" (p.5), based on W4A16 having better minimum recovery than W8A8-INT on V2 tasks.
- Figure 4 caption (p.9): integer activation quantization gets harder at larger model sizes.
- W8A8-INT with plain GPTQ + dynamic activations works at 8B and 405B but shows "noticeable accuracy drops at 70B", fixed by SmoothQuant (p.4). No explanation offered for why 70B is the odd one out.

## Compute cost

Quantization-time cost is not reported (no GPU-hours for GPTQ at 405B). Evaluation cost: 405B needed multi-node evaluation (p.3); RULER at 405B skipped. Inference cost is the main contribution (Tables 5, 6, 9 above).

## Hidden assumptions and implementation tricks

- Hyperparameters tuned on Leaderboard V1 and validated on V2 (p.4); real-world benchmarks are held out, but the tuning budget for AWQ is not described, so the GPTQ-vs-AWQ comparison may not be equally tuned.
- GPTQ uses MSE-optimal clipping; the AWQ comparison in prior work used abs-max. Paper says this "has no overhead and yields consistently better results" (p.4) with no ablation.
- Leaderboard V1 uses Meta's prompts: MMLU and ARC-C as generation tasks, GSM8k with chain-of-thought (p.4). Scores are not comparable with standard lm-eval log-likelihood numbers.
- V2 scores are normalized by subtracting the random baseline (p.5), which is why GPQA and MuSR sit near 4-8 at 8B and recoveries blow up.
- Only linear operators in transformer blocks are quantized; embeddings, LM head and KV cache are left alone (p.4, Limitations p.10).
- Arena-Hard is averaged over two runs; run-to-run spread on BF16 70B is 55.8 vs 58.2 (Table 7), larger than most format gaps.

## Appendix findings

- Table 7 (p.13): Arena-Hard CIs are about +/- 2 to 3 points for every model; all format differences fall inside them. The largest drop is 405B W8A8-INT (64.6 vs 67.4).
- Table 11 (p.14): INT8 Math lvl 5 recovery about 92% at both 70B and 405B, the clearest systematic 8-bit activation loss.
- Table 12 (p.14): AWQ and GPTQ are within about 1 point on every V1 task; the largest gap is 8B MMLU CoT (71.10 GPTQ vs 69.76 AWQ) and Winogrande (78.00 vs 76.80).
- Figures 5, 6 (p.13): pass@10 on HumanEval/HumanEval+; values not extractable.

## Internal inconsistencies I noticed in the extracted text

- 70B BF16 Leaderboard V1 average is 84.20 in Table 1 and Table 12 but 84.40 in Table 2. Table 12 lists 70B MMLU 5-shot 82.37 and MMLU CoT 86.06, Table 2 lists 83.8 and 86.0.
- Table 7 (p.13) has 70B W4A16-INT = 57.0 and W8A8-INT = 56.3; Table 3 (p.5) has 70B W8A8-INT = 57.0 and W4A16-INT = 56.3. Table 1 and Table 8 give GPTQ W4A16 70B = 57.0, agreeing with Table 7. So the two 70B Arena-Hard cells in Table 3 are probably swapped.
- Table 8: AWQ 70B runs 56.3 and 57.0 with average printed as 56.3; Table 1 gives 56.7.
- Table 1 reports MBPP as the third real-world benchmark, while Sec. 3.1 and Table 3 use HumanEval+ and RULER; MBPP is not described in Sec. 3.1.
- Abstract and p.3 say the INT8-vs-FP8 gap at 405B on V2 is 0.7 points; Table 3 shows 48.7 vs 47.9.
These could be extraction artifacts in places; check the PDF before quoting.

## Contradictions with other work stated by the paper

- Li et al. 2024a and Lee et al. 2024b report 10%+ drops for W8A8-INT; this paper reports 1-3% (p.2). Specifically Lee et al. 2024b report a 10-point drop for W8A8-INT 405B on Leaderboard V2 vs FP8; here 0.7 points (p.3).
- Lee et al. 2024b claim AWQ beats GPTQ at 4-bit weight-only; this paper attributes that to suboptimal hyperparameters and finds GPTQ better on real-world tasks, especially coding (p.3). Also contrasts with Lin et al. 2024a and Huang et al. 2024, which favoured AWQ or found a tie on academic subsets (p.4).
- Lee et al. 2024b conclude W8A8-INT is significantly inferior to W8A8-FP and W4A16-INT; refuted "with proper tuning" (p.3).
- Lee et al. 2024b are criticized for omitting open-ended benchmarks and full-precision baselines at 405B (p.3).

## Limitations and open questions

Stated (p.10): KV-cache, input embedding and LM-head compression not studied; multilingual and other specialized use cases not covered.

My reading:
- The calibration claims (random tokens fine at INT8/8B, harmful at INT4; Platypus better than C4) have no supporting table, sample counts or sequence lengths. A controlled calibration-set ablation at W4 on these models is an open gap.
- GPTQ-vs-AWQ differences on Arena-Hard are inside the reported CIs; the coding gap at 8B (HumanEval 67.1 vs 63.0, MBPP 65.8 vs 62.8) is the only substantial one, with no variance reported.
- Three confounded changes (MSE clipping, calibration data, benchmark choice) are offered as the explanation with no ablation separating them.
- No sub-4-bit data, so nothing here speaks to whether GPTQ's advantage persists at 3 or 2 bits.
- Why SmoothQuant is needed only at 70B is unexplained.
- Affiliation note: authors are at Red Hat AI, which maintains vLLM-related tooling [FROM MEMORY]; the format selection is tied to vLLM kernel support.
