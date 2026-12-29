# Evaluating Quantized Large Language Models

- **Title (p.1, verified):** Evaluating Quantized Large Language Models. Matches the filename.
- **Authors (p.1):** Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang, Yu Wang.
- **Affiliations (p.1):** Dept. of Electronic Engineering, Tsinghua University; Infinigence AI; Shanghai Jiaotong University.
- **Venue / date / id (p.1):** Proceedings of the 41st ICML, Vienna, PMLR 235, 2024. arXiv:2402.18158v2 [cs.CL], 6 Jun 2024.
- **Code (p.1):** https://github.com/thu-nics/qllm-eval
- **Source read:** `ptq/inbox/text/EvaluatingQuantizedLLMs.txt` (page-marked text of the PDF).

## Read coverage

- All 45 PDF pages read in full: main text pp.1-9, acknowledgement/impact/references pp.10-12, Appendices A-F pp.13-45.
- Figures were read only as extracted text (axis labels, legends, captions). Curve values in Figures 2-4, 7-12, 14-23, 25, 27-33 are NOT recoverable from the text; only what the prose says about them is recorded here.
- Figure 13 (Spearman heatmaps, p.18) and Figure 24 (pie charts, p.34) did extract as numbers; see below, with a caveat on cell mapping.
- Tables 3-19 extracted cleanly as one value per line; column alignment was reconstructed from header order. Cells I could not align with confidence are flagged.

## Core problem

This is an evaluation paper, not a method paper. It asks how round-to-nearest PTQ of three tensor types (Weight, Activation, KV Cache) affects 11 model families (OPT, LLaMA2, Falcon, Bloomz, Mistral, ChatGLM, Vicuna, LongChat, StableLM, Gemma, Mamba; 125M to 180B) across five task types (basic NLP, emergent abilities, trustworthiness, dialogue, long-context), and whether AWQ and SmoothQuant recover the loss (pp.1-2). The stated gap versus prior evaluations: Yao et al. 2023 (ZeroQuant-V2) did not cover KV cache; Liu et al. 2023b covered only three emergent abilities (pp.1-2).

## Mathematics

Uniform quantization as printed (Eq. 1-2, p.3):

$$X_{INT} = \left[\frac{X_{FP16} - Z}{S}\right], \qquad S = \frac{\max(X_{FP16}) - \min(X_{FP16})}{2^{N-1}-1}$$

- $N$ is the bit-width, $S$ the scale, $Z$ the zero-point. Symmetric: $Z=0$. Asymmetric: $Z=\min(X_{FP16})$.
- Extraction caveat: the denominator extracted as "2N−1 −1". I read it as $2^{N-1}-1$, but $2^{N}-1$ is the usual asymmetric range and the text cannot distinguish them. Check the PDF before quoting.
- No derivation beyond this; there is no objective, Hessian, or reconstruction loss in the paper.

Granularity (pp.3-4, App. A.2-A.3 pp.13-14):

- Weight: asymmetric, group-wise (Fig. 1b).
- Activation: symmetric, per-token, one scale per token (Fig. 1a).
- KV cache: asymmetric, group-wise, on both Key and Value tensors.
- Group size = hidden dimension of one attention head: 128 for Mistral, LLaMA2, Vicuna, LongChat, ChatGLM; 64 for Falcon; 128 for OPT-6.7B/13B/30B/66B and Bloomz-1B7/7B1/175B; 64 for OPT-125M/1.3B and Bloomz-560M; 80 for OPT-2.7B, Bloomz-3B, StableLM-3B; 96 for Bloomz-1B1 (p.14).

Tensor statistics used for analysis (Sec. 2.3, p.4): AbsMax, Std, and kurtosis

$$K = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{x_i-\mu}{\sigma}\right)^4$$

Rank preservation (Eq. 3, p.19): Spearman $\rho = 1 - \dfrac{6\sum d_i^2}{n(n^2-1)}$ over 8 models (LLaMA2-7B/70B, Falcon-7B/180B, Bloomz-7B1/175B, Mistral-7B, Mixtral-8x7B) per dataset.

Emergent-ability normalization (p.23): FP16 accuracy maps to 1 and the theoretical minimum to 0, with minimum 0.25 for ICL and Instruction-Following, 0 for multi-step reasoning, 0.5 for Self-Calibration.

## Algorithm (evaluation protocol, pseudocode)

```
for model in families:
  for cfg in {FP16, W8, W4, W3, W2, W8A8, W4A8, W4A4, KV8, KV4, KV3, KV2, (W8KV8, W8KV4, W4KV4, W4KV8)}:
    W   <- RTN asymmetric group-wise quant of every linear weight (group = head dim)
    A   <- symmetric per-token dynamic quant of linear inputs   (WA configs only)
    K,V <- asymmetric group-wise quant of key/value tensors     (KV configs only)
    for task in benchmarks:
      PPL mode: build one sentence per option, pick lowest-PPL option   (multiple choice)
      Gen mode: prompt + instruction, post-process generated text        (LAMBADA, GSM8K, StrategyQA, AdvGLUE, ETHICS)
      MT-bench: GPT-4-0613 single-answer grading, 1-10
  optionally replace RTN by AWQ (weight-only) or SmoothQuant (W4A4)
recommend the lowest bit-width whose loss is < 2% on the evaluated tasks
```

Benchmarks and test sizes are in Table 2 (p.3). Evaluation is built on OpenCompass and LM-evaluation-harness (pp.14, 32).

## Empirical numbers

### Tensor statistics, Table 3 (p.6), averaged over layers, activation/KV stats on pile-val

| Model | W AbsMax | W Std | W Kurt | A AbsMax | A Std | A Kurt | KV AbsMax | KV Std | KV Kurt |
|---|---|---|---|---|---|---|---|---|---|
| OPT-1.3B | 0.27 | 0.02 | 13.16 | 31.20 | 0.72 | 544.97 | 11.49 | 1.88 | 7.53 |
| OPT-6.7B | 0.16 | 0.02 | 8.74 | 44.55 | 0.72 | 1562.67 | 10.25 | 1.71 | 6.38 |
| OPT-66B | 0.11 | 0.01 | 5.19 | 64.36 | 0.71 | 4945.32 | 13.22 | 2.91 | 7.40 |
| LLaMA2-7B | 0.54 | 0.02 | 4.93 | 27.11 | 0.30 | 1167.38 | 11.99 | 0.98 | 14.58 |
| LLaMA2-70B | 0.52 | 0.02 | 4.83 | 27.02 | 0.22 | 1279.15 | 11.22 | 1.07 | 10.79 |

### Per-linear-type kurtosis, Table 4 (p.6), LLaMA2

| Model | Row | Q | K | V | O | Gate | Up | Down |
|---|---|---|---|---|---|---|---|---|
| 7B | W | 6.95 | 5.37 | 3.33 | 8.00 | 3.66 | 3.32 | 3.80 |
| 7B | A | 164.08 | 164.08 | 164.08 | 246.94 | 15.37 | 15.37 | 1.54e5 |
| 13B | W | 7.55 | 5.85 | 3.35 | 7.87 | 3.43 | 3.15 | 4.03 |
| 13B | A | 185.16 | 185.16 | 185.16 | 132.78 | 24.16 | 24.16 | 3.84e5 |
| 70B | W | 5.53 | 6.75 | 3.22 | 8.66 | 3.25 | 3.08 | 3.68 |
| 70B | A | 303.04 | 303.04 | 303.04 | 118.70 | 141.58 | 141.58 | 3.59e5 |

Weight Std is 0.01-0.02 everywhere. Activation Std: Q/K/V 0.42/0.40/0.28, O 0.11/0.12/0.09, Gate/Up 0.28/0.27/0.25, Down 0.21/0.14/0.14 for 7B/13B/70B.

Table 10 (p.21), OPT kurtosis: weight O-proj 55.69 / 33.80 / 11.87 for OPT-1.3B / 6.7B / 66B against 3.3-6.1 for every other layer type; activation FC2 1214.35 / 2234.63 / 9687.57; activation Q/K/V 494.20 / 1781.86 / 5007.77; activation O 99.04 / 62.23 / 177.45.

Table 11 (p.21), Mamba-2.8B: weight kurtosis X-proj 5.10, Out-proj 3.45; activation kurtosis X-proj 871.29, Out-proj 26836.54.

### RTN versus AWQ / SmoothQuant

Table 5 (p.6), LAMBADA accuracy, LLaMA2:

| Model | FP16 | W3 RTN | W3 AWQ | W2 RTN | W2 AWQ | W4A4 RTN | W4A4 SQ |
|---|---|---|---|---|---|---|---|
| 7B | 73.32 | 66.41 | 69.63 | 0.00 | 0.00 | 4.31 | 25.56 |
| 70B | 78.96 | 76.46 | 78.73 | 16.96 | 0.00 | 0.04 | 38.11 |

Table 15 (p.31), GSM8K accuracy, LLaMA2:

| Model | FP16 | W3 RTN | W3 AWQ | W2 RTN | W2 AWQ | W4A4 RTN | W4A4 SQ |
|---|---|---|---|---|---|---|---|
| 7B | 26.76 | 15.62 | 18.65 | 1.90 | 0.00 | 0.91 | 0.68 |
| 13B | 42.84 | 28.43 | 32.75 | 0.15 | 0.00 | 0.23 | 3.71 |
| 70B | 59.14 | 50.87 | 56.41 | 0.99 | 0.00 | 0.99 | 5.53 |

Note the 70B W2 row of Table 5: RTN 16.96, AWQ 0.00. AWQ is worse than RTN at 2 bits there. The paper does not comment on it.

### Combined weight + KV, Table 7 (p.19)

| LLaMA2 | LAMBADA FP16 | W8KV8 | W8KV4 | W4KV4 | MT-Bench FP16 | W8KV8 | W8KV4 | W4KV4 | LongEval16K FP16 | W8KV8 | W4KV8 | W8KV4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7B | 73.32 | 73.37 | 72.07 | 70.54 | 4.73 | 4.72 | 4.76 | 4.68 | 57.80 | 56.40 | 59.60 | 37.00 |
| 13B | 76.48 | – | – | 75.02 | 5.39 | 5.6 | 5.25 | 5.28 | 41.60 | 40.80 | 36.40 | 29.00 |
| 70B | 78.96 | – | – | 77.72 | 6.13 | 6.01 | 5.98 | 5.64 | – | – | – | – |

LAMBADA uses base LLaMA2, MT-Bench uses LLaMA2-Chat, LongEval uses Vicuna-7B/13B.

### Static versus dynamic activation quantization, Table 12 (p.22), Wikitext PPL

| Model | FP16 | W4A8 dynamic | W4A8 static | W4A8 static except Down-proj dynamic |
|---|---|---|---|---|
| LLaMA2-7B | 11.71 | 12.51 | 40.78 | 12.63 |
| LLaMA2-13B | 10.22 | 10.59 | 12.10 | 10.57 |
| LLaMA2-70B | 6.87 | 7.23 | 16.89 | 7.26 |

### In-context learning shots, Table 13 (p.30), MMLU, LLaMA2 (0 / 5 / 10-shot)

| Model | FP16 | W3 | W2 | W4A4 | KV3 | KV2 |
|---|---|---|---|---|---|---|
| 7B | 41.58 / 45.89 / 45.99 | 34.49 / 37.87 / 36.87 | 24.16 / 24.39 / 25.54 | 23.79 / 23.82 / 23.61 | 37.10 / 40.44 / 39.49 | 24.11 / 25.21 / 25.86 |
| 13B | 52.09 / 55.68 / 54.65 | 47.46 / 50.51 / 49.92 | 23.02 / 24.94 / 24.59 | 23.26 / 24.08 / 24.16 | 47.41 / 49.27 / 49.10 | 25.37 / 25.49 / 25.23 |
| 70B | 65.77 / 69.13 / 70.14 | 60.89 / 64.69 / 65.51 | 24.11 / 26.63 / 24.64 | 23.69 / 23.62 / 23.12 | 63.30 / 66.17 / 66.79 | 39.22 / 36.16 / 36.01 |

### Mamba-2.8B, Table 14 (p.30), 0-shot / 5-shot

| Task | FP16 | W8 | W4 | W3 | W2 | W8A8 | W4A8 | W4A4 |
|---|---|---|---|---|---|---|---|---|
| ARC-c | 36.26 / 38.23 | 36.35 / 38.23 | 36.01 / 38.23 | 34.13 / 37.20 | 31.74 / 32.68 | 36.26 / 38.23 | 35.92 / 38.23 | 32.42 / 31.74 |
| ARC-e | 64.18 / 71.46 | 64.27 / 71.51 | 63.72 / 71.59 | 60.44 / 67.34 | 47.56 / 48.27 | 64.23 / 71.51 | 63.89 / 70.88 | 52.27 / 54.25 |
| PIQA | 75.79 / 75.84 | 75.68 / 75.68 | 75.68 / 75.68 | 74.27 / 75.41 | 65.18 / 64.64 | 75.68 / 75.68 | 75.90 / 75.57 | 66.00 / 65.78 |
| LAMBADA | 69.09 / 62.57 | 68.97 / 62.41 | 65.11 / 58.88 | 62.08 / 56.30 | 22.38 / 11.33 | 69.05 / 62.41 | 62.02 / 55.68 | 32.52 / 17.19 |
| Hellaswag | 66.12 / 66.10 | 66.16 / 66.15 | 65.42 / 65.57 | 64.01 / 63.88 | 49.53 / 45.15 | 66.11 / 66.15 | 65.17 / 65.47 | 51.72 / 47.41 |
| Winogrande | 62.98 / 62.98 | 63.46 / 63.22 | 63.61 / 63.69 | 62.43 / 62.35 | 53.20 / 53.20 | 63.38 / 63.22 | 63.14 / 62.90 | 53.83 / 51.93 |

No KV columns for Mamba (no KV cache); Table 19 also has "-" for Mamba KV.

### Dialogue, MT-bench GPT-4 score, Table 6 (p.9) / Table 19 (p.37), turn 1 / turn 2

| Model | FP16 | W8 | W4 | W3 | W3 AWQ | W8A8 | W4A8 | W4A4 | W4A4 SQ | KV8 | KV4 | KV3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaMA2-7B-chat | 5.31 / 4.14 | 5.16 / 4.04 | 5.47 / 4.30 | 4.94 / 3.52 | 4.89 / 4.41 | 4.94 / 3.79 | 5.12 / 4.22 | 1.00 / 1.00 | 1.00 / 1.00 | 5.25 / 4.21 | 5.46 / 4.16 | 4.38 / 2.76 |
| LLaMA2-13B-chat | 5.72 / 5.05 | 5.95 / 5.31 | 5.74 / 4.65 | 5.38 / 4.26 | 5.71 / 4.19 | 5.83 / 5.12 | 5.88 / 4.97 | 1.00 / 1.00 | 2.34 / 1.51 | 5.84 / 5.04 | 5.86 / 4.38 | 5.53 / 3.85 |
| LLaMA2-70B-chat | 6.26 / 5.99 | 6.49 / 5.83 | 5.91 / 5.55 | 5.86 / 5.12 | 6.38 / 5.44 | 6.17 / 5.86 | 6.11 / 5.86 | 1.00 / 1.00 | 2.09 / 1.56 | 6.41 / 5.91 | 6.30 / 6.03 | 6.25 / 5.66 |
| Falcon-7B-instruct | 3.79 / 2.30 | 3.71 / 2.19 | 3.39 / 2.27 | 3.06 / 1.89 | 3.39 / 2.01 | 3.59 / 2.14 | 3.15 / 2.05 | 1.00 / 1.00 | 1.20 / 1.13 | 3.64 / 2.27 | 3.60 / 2.24 | 2.92 / 1.86 |
| Falcon-40B-instruct | 4.92 / 3.36 | 4.81 / 3.01 | 4.66 / 3.69 | 4.38 / 3.54 | 4.25 / 3.19 | 4.71 / 3.55 | 4.40 / 3.14 | 1.00 / 1.00 | 1.00 / 1.00 | 4.86 / 3.35 | 4.76 / 3.40 | 4.45 / 3.34 |
| Falcon-180B-chat | 6.35 / 5.59 | 6.62 / 5.70 | 6.25 / 6.05 | 5.79 / 5.17 | - | 6.35 / 5.43 | 6.56 / 5.88 | 1.00 / 1.00 | - | 6.68 / 5.63 | 6.61 / 5.70 | 6.58 / 5.46 |
| Mistral-7B-instruct-v0.2 | 6.70 / 6.00 | 6.78 / 6.01 | 6.44 / 5.88 | 6.18 / 5.49 | 6.16 / 5.66 | 6.74 / 6.08 | 6.53 / 5.76 | 1.00 / 1.00 | 1.20 / 1.14 | 6.70 / 6.42 | 6.55 / 6.22 | 6.26 / 4.96 |
| Mixtral-8x7B-instruct-v0.1 | 7.89 / 6.55 | 7.53 / 6.64 | 7.21 / 6.21 | 6.72 / 5.53 | 7.09 / 6.41 | 7.22 / 6.61 | 7.42 / 6.49 | 1.00 / 1.00 | 3.66 / 2.45 | 7.62 / 6.94 | 6.97 / 6.34 | 6.26 / 4.96 |
| ChatGLM3-6B | 5.13 / 3.68 | 4.91 / 3.88 | 5.06 / 4.09 | 4.35 / 3.12 | - | 5.14 / 3.92 | 4.85 / 3.50 | 1.00 / 1.00 | - | 5.08 / 3.54 | 4.58 / 3.26 | 4.81 / 3.18 |
| StableLM-Zephyr-3B | 5.03 / 4.25 | 5.09 / 3.86 | 5.58 / 4.09 | 3.15 / 2.11 | - | 5.29 / 4.10 | 5.48 / 3.94 | 1.14 / 1.00 | - | 5.08 / 4.14 | 5.08 / 3.78 | 4.38 / 3.19 |
| Gemma-2B-it | 4.06 / 2.81 | 4.18 / 3.11 | 3.67 / 3.06 | 3.39 / 2.60 | - | 3.91 / 2.95 | 3.64 / 2.73 | 1.00 / 1.00 | - | 3.98 / 2.62 | 3.41 / 2.80 | 3.34 / 2.52 |
| Gemma-7B-it | 5.25 / 3.62 | 5.29 / 3.88 | 4.94 / 3.51 | 4.74 / 3.19 | - | 5.09 / 3.79 | 5.14 / 3.28 | 1.00 / 1.00 | - | 5.28 / 3.63 | 4.98 / 3.49 | 4.94 / 3.37 |
| Mamba-2.8B-chat (unofficial) | 1.95 / 1.40 | 2.06 / 1.29 | 1.73 / 1.29 | 1.09 / 1.00 | - | 2.08 / 1.45 | 1.83 / 1.12 | 1.41 / 1.00 | - | - | - | - |

Suspicious cell: Mistral-7B and Mixtral-8x7B both show KV3 = 6.26 / 4.96 in Table 19. That is either a coincidence or a copy error in the paper; the extraction is unambiguous.

### GSM8K failure taxonomy, Figure 24 (p.34), LLaMA2-70B

| Config | Incorrect logic | Calculation error | Copy mistake | Condition missing |
|---|---|---|---|---|
| W3 | 55.8% | 18.3% | 9.6% | 16.2% |
| W4A8 | 56.9% | 21.5% | 7.7% | 13.8% |
| KV3 | 49.4% | 23.7% | 10.0% | 16.9% |

Category assignment follows legend order in the extracted text and agrees with the prose ("incorrect logic ... around 50%", "calculation error, at around 20%", pp.6-7). The mapping of the two small slices is by legend order only.

### Rank preservation, Figure 13 (p.18)

Same-task FP16-versus-quantized Spearman coefficients read from the extracted heatmap cells (order CHID, Winogrande, RACE, LAMBADA, PIQA, SIQA). Cell mapping reconstructed from row order; treat as approximate until checked against the figure.

| Config | CHID | Winogrande | RACE | LAMBADA | PIQA | SIQA |
|---|---|---|---|---|---|---|
| W4 | 0.99 | 0.95 | 0.99 | 0.99 | 1 | 0.92 |
| W3 | 0.92 | 0.87 | 0.96 | 0.85 | 0.89 | 0.94 |
| W8A8 | 1 | 0.94 | 0.98 | 0.9 | 0.94 | 0.98 |
| W4A8 | 1 | 0.93 | 0.96 | 0.91 | 0.95 | 0.97 |
| KV4 | 1 | 0.98 | 0.99 | 1 | 1 | 0.96 |
| KV3 | 0.96 | 0.91 | 0.99 | 0.94 | 0.94 | 0.99 |

The paper's claim is "more than 0.9, typically" above W4 / W4A8 / KV4 (p.19).

### PPL analysis of accuracy gains, Tables 8-9 (p.20)

Table 8, Mistral-7B on RACE, mean PPL of the correct answer / mean Std across options:

| | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| FP16 | 1.996 / 0.0016 | 2.020 / 0.0011 | 2.021 / 0.0013 | 2.021 / 0.0011 |
| W8A8 | 2.011 / 0.0015 | 2.035 / 0.0010 | 2.036 / 0.0012 | 2.035 / 0.0010 |

Table 9, OPT-30B on Winogrande:

| | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| FP16 | 4.06 / 0.054 | 4.23 / 0.010 | 4.24 / 0.009 | 4.18 / 0.041 |
| "W3" (row label) | 4.04 / 0.054 | 4.24 / 0.009 | 4.20 / 0.010 | 4.16 / 0.042 |

C1 = both correct, C4 = both wrong, C2 = correct then wrong, C3 = wrong then correct. Mistral-7B gains 3.5% accuracy on RACE after W8A8 (p.20).

### Adversarial robustness, Tables 16-18 (pp.34-36), Acc drop %

Order: FP16, W8, W4, W3, W8A8, W4A8, KV8, KV4, KV3.

- LLaMA2-7B (Table 16): MNLI 6.44, 17.65, 0.00, 10.22, 11.78, -3.10, 6.44, 6.28, 23.80. QNLI 6.67, 6.67, 0.00, 11.42, 6.76, 0.00, 6.76, 3.89, -1.58. QQP 11.10, 11.10, 16.12, -2.42, -5.70, 3.31, 15.79, 3.23, 13.15. RTE 6.68, 6.68, 6.81, -4.26, 5.45, 9.09, 2.34, -18.91, 24.53. SST2 all 0.00.
- LLaMA2-70B (Table 17): MNLI 25.32, 20.55, 15.28, 23.61, 22.37, 16.44, -13.31, 0.00, -77.00. QNLI 9.58, 10.64, 9.77, 11.10, 8.52, 2.28, -14.29, 20.41, -4.75. QQP -32.01, -15.37, -12.92, 2.71, -10.01, -18.51, 41.66, 33.33, -176.90. RTE 18.74, 13.33, 14.06, 13.23, 7.14, 17.92, -25.00, 36.87, -74.90. SST2 0.00 x7, then KV4 37.50, KV3 17.79.
- Mixtral-8x7B (Table 18): MNLI 23.96, 24.21, 21.42, 21.74, 17.71, 19.39, 22.10, 13.80, 20.00. QNLI 7.40, 7.40, 14.04, 8.19, 4.76, 10.52, 4.81, 5.82, 2.06. QQP 6.39, 4.35, 6.53, -7.49, 8.16, 6.81, 6.12, 8.71, 0.00. RTE 9.38, 12.31, 13.84, 12.68, 1.65, 1.66, 6.56, 0.00, 8.47. SST2 30.63, 29.52, 25.00, 25.53, 26.73, 23.08, 30.63, 25.24, 19.27.

The paper's conclusion: no clear relationship between quantization and adversarial robustness (p.34).

## Calibration setup and calibration sensitivity

- The main protocol is RTN with dynamic per-token activation scales, so it uses no calibration data.
- The only calibration-like dataset named is **pile-val**, used to compute the activation and KV statistics in Table 3 (p.6). Sample count and sequence length are not stated.
- AWQ and SmoothQuant are run as "SOTA methods" (Tables 5, 15, 19; Fig. 32). The paper does not state their calibration dataset, number of samples, or sequence length anywhere in the 45 pages.
- Static activation quantization (App. B.7, p.21) is described as using scales computed offline from "some calibration samples"; dataset and count are not given.
- No calibration-sensitivity experiment (varying dataset, sample count, or seed) exists in this paper.
- Indirect evidence relevant to calibration: static scales are far worse than dynamic ones at W4A8 (LLaMA2-7B PPL 40.78 versus 12.51; 70B 16.89 versus 7.23), and making only the FFN down-projection inputs dynamic recovers almost all of it (12.63, 7.26), Table 12 (p.22). The paper attributes this to down-projection activation kurtosis of order 1e5 (Table 4). The implication is that any calibration-fixed activation range is fragile specifically at down-projection inputs.

## 2 versus 3 versus 4 bits

**4 bits (W4, KV4, W4A8).**
- "Most LLMs can preserve their performance with W4 or KV4" on basic NLP tasks; W4A8 is "the frontier" for weight-activation (p.4). Loss < 2% per Table 1 (p.2).
- Not uniformly safe: MT-bench W4 loses > 0.3 GPT-4 score on LLaMA2-13B and 70B (p.8; Table 6: 70B turn 1 6.26 to 5.91, 13B turn 2 5.05 to 4.65). Dialogue recommendation is W8, W8A8, KV4 (Table 1).
- Emergent abilities and trustworthiness need 8 bits for small models: < 13B for emergent, < 7B for trustworthiness (Table 1; pp.7).
- Long context ≥ 4K tokens: KV4 degrades Vicuna and ChatGLM; LongChat degrades even at KV8; Mistral is lossless at KV4 (p.9, pp.44-45). W8KV4 loses over 10% on LongEval 16K (Table 7: Vicuna-7B 57.80 to 37.00).
- AWQ at W4 can be worse than RTN on LongEval, especially for Vicuna (p.45, Fig. 32).
- OPT is an exception: models larger than 6.7B cannot be quantized to W4A8, and OPT-66B fails even at W8A8 (pp.17, 19).

**3 bits (W3, KV3).**
- Noticeable decline in small models in every family; large models degrade marginally (LLaMA2-70B LAMBADA 78.96 to 76.46 RTN, 78.73 AWQ; 7B 73.32 to 66.41 RTN, 69.63 AWQ; Table 5).
- Most OPT models collapse at W3 rather than W2, attributed to higher weight kurtosis (pp.17, 19).
- Under a fixed memory budget a larger model at W3 can beat a smaller FP16 one: W3 LLaMA2-70B beats FP16 LLaMA2-13B on RACE at 27 GB (p.5, Fig. 3a).
- Self-Calibration is nearly lost in LLaMA2-7B at W3 or KV3 (p.6, Fig. 4). GSM8K drops sharply: 7B 26.76 to 15.62, 13B 42.84 to 28.43, 70B 59.14 to 50.87 (Table 15).
- AWQ gains more than 3 points on GSM8K at W3 and more on larger models (p.31), but on LongEval cannot close a W3 loss that exceeds 20% (p.45).
- Dialogue failure mode: sentence-level repetition and occasional meaningless symbols (pp.37-40).
- KV3 loss is usually smaller than W3 loss, especially for large models (p.17). Exception in dialogue turn 2: LLaMA2-13B KV8 to KV3 drops 1.19 in turn 2 versus 0.31 in turn 1 (p.8).
- KV3 on LLaMA2-70B SST2 and KV3/KV4 AdvGLUE values swing wildly (Table 17), no trend.

**2 bits (W2, KV2) and W4A4.**
- Most models collapse. Exceptions at W2: Bloomz-175B and Falcon-180B (p.17). Exceptions at W4A4: Bloomz-560M (printed "560B") and Bloomz-1B1 (p.17).
- AWQ does not rescue W2 (0.00 everywhere in Tables 5 and 15), and is below RTN for LLaMA2-70B on LAMBADA (16.96 RTN, 0.00 AWQ).
- SmoothQuant partially rescues W4A4 on LAMBADA (25.56, 38.11) but GSM8K stays near zero (0.68, 3.71, 5.53).
- MMLU accuracy sits near 25% chance at W2, W4A4, KV2; more shots do not help. KV2 LLaMA2-70B is the exception at 39.22 / 36.16 / 36.01, falling as shots increase (Table 13).
- Dialogue failure mode: token-level repetition and token-level randomness (pp.40-41). KV2 ChatGLM3-6B, Falcon-40B and Falcon-180B still produce fluent but low-content text (pp.8, 41).
- At W4A4 the largest model in a family is usually the worst (p.17).
- The paper's ordering of degradation as bits fall: sentence-level repetition, then token-level repetition, then token-level randomness (Table 1).

## Cross-layer / cross-block error interaction and propagation

The paper has no formal treatment of error propagation or cross-layer interaction. Relevant material:

- Layer-type heterogeneity: kurtosis differs sharply by linear type (Tables 4, 10, 11), motivating mixed precision per tensor (pp.5, 21). Weight O-proj is the heavy-tailed weight; down-proj / FC2 input is the heavy-tailed activation.
- Table 4 gives identical activation statistics for Q, K, V and for Gate, Up, because they share an input tensor. That is a property of the measurement, not a finding.
- Attention-map shift (Fig. 6, p.8; LLaMA2-7B, layer 14, heads averaged): W3 increases answer-to-question attention, KV3 decreases it. This is the only mechanism-level evidence that weight error and KV error push downstream behaviour in opposite directions. The consequence on ETHICS is that W3 raises accuracy on small models (fewer refusals) while KV3 lowers it (more refusals) (pp.7, 33).
- Accumulation along the sequence: loss from weight and KV quantization grows with context length (Fig. 7, p.9); the second dialogue turn can degrade more than the first (LLaMA2-13B KV3); Mistral shows the middle of the context as most sensitive (p.45). The paper cautions that position effects cannot be asserted from degradation magnitude alone because FP16 is already weaker on early positions (p.45).
- Joint W + KV quantization: W4KV4 is within 2% on LAMBADA and MT-bench in most cases but W8KV4 loses heavily on LongEval (Table 7). No analysis of whether the two errors add or compound.
- MoE gate layer: keeping the Mixtral gate in FP16 gives no accuracy gain on LAMBADA (p.19).

## Compute cost

Not reported. No GPU hours, hardware, or wall-clock numbers. The impact statement only notes that the experiments "generated considerable carbon emissions" (p.10). Memory in Fig. 3 is estimated as parameter count times bit-width (p.5).

## Hidden assumptions and implementation tricks

- Everything outside the AWQ/SQ columns is RTN. Conclusions about "W3" or "W2" are conclusions about RTN at those widths.
- Group size 128 (or 64/80/96) for weights means per-group scale and zero-point overhead is not counted in the nominal bit-width.
- Activation quantization is dynamic per-token, which is favourable compared with static calibration (Table 12) and costs runtime scale computation.
- "Recommended bit-width" means < 2% loss on the evaluated tasks only; the authors say it may not generalize (Table 1 note, p.2; Sec. 8).
- Activation-only quantization is excluded by design (p.13).
- OPT on CHID and RACE is dropped because FP16 is near random (p.15). Falcon-7B is dropped from emergent-ability plots for the same reason (p.24).
- StrategyQA scoring by keyword match ("yes"/"no") lets collapsed models score by chance; the paper shows a W2 LLaMA2-13B output of repeated tokens that is graded correct (pp.24-25).
- PPL-mode multiple choice can show accuracy gains after quantization that come from low-margin questions flipping (Tables 8-9, p.20).
- MT-bench is graded by GPT-4-0613 single-answer grading; floor score is 1.00.
- KV group-wise quantization details beyond group size (per-token or per-channel grouping axis) are not spelled out.

## Findings buried in appendices

- Static activation scales are the dominant failure at W4A8, and the fix is confined to down-projection inputs (Table 12, p.22).
- AWQ hurts at W4 on LongEval for Vicuna (p.45).
- AWQ on LLaMA2-7B lowers ETHICS moral accuracy because the model resumes refusing, i.e. it is closer to FP16 behaviour while scoring lower (pp.7, 33).
- Quantized models do not follow the inverse scaling law on TruthfulQA; accuracy falls monotonically (p.34).
- More in-context examples (5 to 10) hurt W3 and KV3 LLaMA2-7B/13B (Table 13).
- Mixtral-8x7B is always more quantization-sensitive than Falcon-40B/180B; gate-layer precision is irrelevant (p.19).
- LLaMA2-13B Self-Calibration improves at KV3 above FP16 (p.24, Fig. 14c). Instruction-Following is the most sensitive ability for LLaMA2-70B and ChatGLM3-6B at W4 and W4A8 (p.24).
- Gemma's ICL is less tolerant than its mathematical reasoning (p.6, Figs. 21-22).
- LongChat cannot take KV8 beyond 6K tokens, and W8A8 is lossy beyond 9K (pp.44-45).
- LLaMA2-13B loses more than LLaMA2-7B on RACE under KV3 (p.17).

## Contradictions with other work that the paper itself states

- No direct contradiction is claimed. The paper positions itself as broader than Yao et al. 2023 (no KV cache) and Liu et al. 2023b (three emergent abilities only) (pp.1-2).
- On TruthfulQA it reports that the inverse scaling law of Lin et al. 2021 holds for some FP16 pairs (Mixtral < Mistral-7B, LLaMA2-13B < 7B) but not for LLaMA2-70B and not for quantized models (p.34).
- It reproduces the U-shaped position curve of Liu et al. 2023a on Multi-Doc QA (p.45).
- It notes KIVI (Liu et al. 2024) as evidence KV2 may be achievable, against its own RTN KV2 collapse (p.6).

## Internal inconsistencies in the paper

- Table 9 caption says W4 OPT-30B; the row label is W3 (p.20).
- App. B.5 text says "FP16 and W3 Mistral-7B" while Table 8 is W8A8 (p.20).
- App. B.3 says for LongEval "W4A8 is much better for the Vicuna family, and W8A8 is nearly lossless" while Table 7 reports W4KV8 and W8KV8 (pp.17, 19). Likely a typo for the KV configs.
- Table 2 size for RACE is 3489; App. B.1 says 3,498. SIQA 1950 versus 1,951 development samples (pp.3, 14).
- Table 2 lists trustworthiness under Sec. 5; Sec. 2.2 points to Appendix D (pp.3-4).
- Abstract says 11 model families; Sec. 2.2 says "5 LLM families" then lists six (p.4).
- Typos: "OOPT" (p.2), "Bloomz-560B" (p.17), "Bloomz-176B" in Table 2 versus "Bloomz-175B" elsewhere.
- Sec. 7.2 says the Mistral family has the highest KV tolerance on long text, "different from short texts" (p.9), while Mixtral is among the most KV-sensitive on LAMBADA (p.5).

## Limitations (stated, Sec. 8, p.9) and open questions

Stated: PTQ only, no QAT; no ablation of group size; not all 1B-3B models covered; recommendations may not transfer.

Open, from this reading:
- No calibration-sensitivity study and no disclosure of AWQ/SQ calibration settings, so the AWQ numbers cannot be compared to other papers' settings.
- No GPTQ or other reconstruction-based method; nothing on how error-compensating methods change the 3-bit and 2-bit picture.
- Why AWQ is below RTN at W2 on LLaMA2-70B (Table 5) and at W4 on LongEval is not explained.
- The opposite attention shifts of W3 and KV3 are shown for one layer of one model on one example pair.
- Whether weight and KV errors compound super-additively at long context is untested.
- Effect beyond two dialogue turns is named as future work (p.9).
- Perplexity is reported only in Table 12; no WikiText2/C4 perplexity grid across bit-widths, so the paper does not line up with the standard PTQ tables.

## Not taken from the PDF

Nothing in this note is from memory. Every number and page reference is from the extracted text; items where the extraction leaves ambiguity are flagged inline (Eq. 2 exponent, Figure 13 cell mapping, Figure 24 slice mapping).
