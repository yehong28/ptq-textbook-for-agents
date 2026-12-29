# Exploring the Trade-Offs: Quantization Methods, Task Difficulty, and Model Size in Large Language Models From Edge to Giant

**Title check: the title on p.1 does NOT match the task title, but it is the same paper.** The task names "A Comprehensive Evaluation of Quantized Instruction-Tuned Large Language Models: An Experimental Analysis up to 405B" (arXiv 2409.11055). Page 1 of the PDF prints the title above. The margin stamp on p.1 is arXiv:2409.11055v6, the same arXiv ID, and the p.1 footnote sends the reader to arxiv.org/abs/2409.11055 for the appendix. The PDF is therefore version 6 of the requested paper under a new title. Its content is what the task describes: four PTQ methods applied to 12 instruction-tuned models from 1B to 405B, scored on 13 datasets. [FROM MEMORY] The "Comprehensive Evaluation ... up to 405B" title is the one carried by the earlier arXiv versions. The local file name and line 1 of the text extraction (a header added by the extraction step, not PDF content) still use the old title.

- **PDF**: `ptq/inbox/pdf/InstructionEvaluation405B.pdf` (21 pages)
- **Authors (p.1)**: Jemin Lee, Sihyeong Park, Jinse Kwon, Jihun Oh, Yongin Kwon (corresponding author)
- **Affiliations (p.1)**: Electronics and Telecommunications Research Institute (Lee, J. Kwon, Y. Kwon); Korea Electronics Technology Institute (Park); Neubla (Oh)
- **Venue / status**: none printed anywhere in the PDF. The layout (bracketed author-year citations, an "Ethical Statement" heading on p.8, a p.1 footnote that moves the appendix to arXiv) is that of a page-limited conference camera-ready. [FROM MEMORY] IJCAI 2025.
- **arXiv stamp (p.1 margin)**: arXiv:2409.11055v6 [cs.CL], 4 Jun 2025
- **Code**: no repository, no released checkpoints, no evaluation logs. The only links are the appendix pointer (p.1), the two Hugging Face leaderboard documentation pages (footnotes 1-2, pp.15-16), a Colab notebook for the score normalization (footnote 3, p.16: `colab.research.google.com/drive/1-aPrFJjwdifhVLxzJcsYXeebqNi_5vaw`, underscore assumed where the text layer shows a gap), the calibration-dataset pages (footnotes 4-8, pp.17-18) and the third-party tool repositories in the references (AutoAWQ, AutoGPTQ, llm-compressor; pp.8-9).

## Read coverage

- 21 pages, all read in full. Main text pp.1-7 (Sections 1-6, Tables 1-2, Figures 1-2). Acknowledgments and Ethical Statement p.8. References pp.8-9, read through to resolve citations. Appendix contents p.10. Appendix A p.11 (Table 3). Appendix B p.12 (Tables 4-5). Appendix C.1-C.6 pp.12-15, with its Tables 6-8 on pp.19-20. Appendix D.1-D.5 pp.15-18 (Figures 3-7 are configuration listings), with Table 9 on p.21. Nothing was skimmed or skipped.
- Read from both sources: the page-marked text for every page and all seven rendered three-page PDF chunks. The rendered pages were legible for layout, colour coding and figure structure. For the dense tables I took the digits from the PDF text layer and checked every row arithmetically (delta against FP16, mean of six). I then opened Figure 2 and every table cell that failed a check (Tables 1, 2, 5 and 7; listed under "Printed anomalies") at higher magnification in a PDF viewer. All of them are printed as transcribed, so the anomalies are in the paper, not in the extraction.
- Not recovered: point values of the nine traces in the Figure 2 radar chart (p.7; radial axis 4 to 10). Nothing is lost, because the three plotted models have their numbers printed in Table 6. Figure 1 (p.2) is a pipeline schematic whose score cells are placeholders. The red/green cell shading of Tables 1, 2, 4, 5, 6, 7 is not transcribed.
- There is no equation number anywhere in the paper; the single displayed formula (p.16) is unnumbered.
- No text addressed to a reader or agent was found in the PDF.
- [FROM MEMORY] marks anything not in the PDF. "(mine)" marks my own arithmetic or derivation from printed numbers; those values are not printed in the paper.

## Core problem

This is an evaluation study. It proposes no quantization method.

What is missing without it (pp.1-2, p.4): PTQ papers report perplexity and a few older benchmarks (ARC, HellaSwag, Winogrande, MMLU), which the authors consider too easy for current models and exposed to training-data contamination. Llama-3.1, 3.2 and 3.3 had not been examined across the 1B to 405B range. Category-level analysis with an LLM judge, and manual inspection of the judge's decisions, were absent. The public Open LLM Leaderboards hold almost no quantized entries (p.2, p.11).

Claimed fix: quantize 12 instruction-tuned models (Vicuna, Gemma, Llama-2, Llama-3.1, 3.2, 3.3) with GPTQ, AWQ, SmoothQuant and FP8, and score every variant in one environment on the six Open LLM Leaderboard-v1 tasks, the six Leaderboard-v2 tasks and MT-Bench (pp.1-2, 4-5). Five research questions organise the results (p.1): RQ1 quantized large model against smaller FP16 model; RQ2 differences between methods; RQ3 model size and architecture; RQ4 task difficulty; RQ5 free-form dialogue quality under a GPT-4 judge.

Headline findings as the authors state them (p.2 bullets; boxes on pp.5-7):
1. Quantized larger models usually beat smaller FP16 models, except on instruction following (IFEval) and hallucination (TruthfulQA).
2. FP8 is the most stable format, especially at 405B where SmoothQuant fails; AWQ usually beats GPTQ among weight-only methods.
3. Small models lose a lot at 4 bits, especially with GPTQ; 70B models are stable at 4 bits.
4. Harder tasks do not always lose more; quantization amplifies a model's existing weaknesses.
5. On MT-Bench, Coding and STEM fall the most and Reasoning sometimes rises; the GPT-4 judge makes mistakes.

Several of these are stronger than the tables allow. See "Limitations".

## Mathematics

The paper contains no quantization mathematics: no quantizer definition, no objective, no derivation, no theorem. Its only formula is the score normalization. Everything else below is reconstruction and is labelled.

### Score normalization (unnumbered display, App. D.2, p.16)

$$\text{normalized\_score} = 100 \times \frac{\text{raw\_score} - \text{lower\_bound}}{\text{higher\_bound} - \text{lower\_bound}}$$

Rules stated with it (p.16):
- Tasks without subtasks (GPQA, MMLU-PRO): lower bound $= 1/\text{num\_choices}$, higher bound $= 1$.
- Tasks with subtasks (MuSR, BBH): normalize each subtask, then average.
- Generative tasks (MATH, IFEval): lower bound 0, so exact-match or strict accuracy passes through.
- Purpose: put tasks with different random-guess baselines on one 0 to 100 scale.

The normalization is described for Leaderboard-v2 only. Sec. 4.2 (p.5) says v1 and v2 share the same normalization, but the v1 description (pp.15-16) lists raw metrics (`acc_norm`, `acc`, `mc2`) and the v1 numbers look unnormalized (mine).

Consequences (my derivation). Write $\ell$ for the lower bound, $a$ for raw accuracy on $n$ items, $\tilde s$ for the normalized score.

$$a = \ell + (1-\ell)\,\frac{\tilde s}{100}, \qquad \Delta a = (1-\ell)\,\frac{\Delta\tilde s}{100}, \qquad \mathrm{SE}(\tilde s) = \frac{100}{1-\ell}\sqrt{\frac{a(1-a)}{n}}$$

- GPQA, $\ell = 1/4$: Llama-2-7B-Chat's 1.59 is a raw accuracy of 26.2%; Llama-3.1-405B's 26.25 is 44.7%.
- MMLU-PRO, $\ell = 1/10$: the 405B SmoothQuant score 18.24 is a raw accuracy of 26.4% against 64.0% for FP16 (60.01).
- Noise is amplified by $1/(1-\ell)$. For GPQA with $n = 448$ (Table 3) and $a = 0.30$, one normalized score has a standard error of about 2.9 points.
- A model at chance scores 0. [FROM MEMORY] The Hugging Face implementation clips below-chance results to 0, which would create a floor for the weakest models; the paper does not say.

### Aggregates (not written as formulas in the paper)

- Leaderboard average: $\text{Avg} = \tfrac16\sum_{t=1}^{6} s_t$, unweighted. Verified (mine): it reproduces 97 of the 100 printed row averages in Tables 1, 2, 4, 5 to within 0.01; the three exceptions are under "Printed anomalies".
- Delta: $\Delta = s^{\text{quant}} - s^{\text{FP16}}$ in percentage points, shown with an arrow. The prose writes these with a percent sign (for example the GSM8k loss of 25.32 for Llama-3.2-1B, p.6). They are absolute points. That GSM8k loss is 76% in relative terms (33.36 to 8.04; mine). 521 of the 532 printed delta cells equal the difference of the printed scores to within 0.01; the other 11 are under "Printed anomalies" (mine).
- MT-Bench: Table 6's Avg is the mean of the eight category scores, and equals Table 7's Avg (mine, all 12 models).

### Storage column (not defined in the paper; my reconstruction)

$$\text{Storage (GB)} = P_{\text{billions}} \times \frac{b_W}{8}$$

This reproduces every printed storage value (7B at 16 bits = 14, 405B at 4 bits = 202.5) except the two SmoothQuant rows of Llama-3.2, which are printed at the 4-bit size. It is a nominal figure: it ignores the FP16 embeddings and `lm_head` (excluded from quantization in every llmcompressor recipe, Figs 5-7) and the per-group metadata. For group size $g$ with a scale of $b_s$ bits and a zero-point of $b_z$ bits per group, the effective width is

$$b_{\text{eff}} = b_W + \frac{b_s + b_z}{g}$$

With $g = 128$ and 16-bit fields (my assumption; the paper gives no storage format), that is 4.25 bits for asymmetric AWQ and 4.125 bits for symmetric GPTQ.

### The four methods

The paper describes them in words only (p.2, p.16). Formulas are in this project's notes, not in this PDF:
- GPTQ: layer-wise, updates weights using inverse-Hessian information (p.2, p.16). Objective $\arg\min_{\hat W}\lVert WX-\hat WX\rVert_2^2$ (GPTQ paper Eq. 1; `ptq/papers/GPTQ.md`).
- AWQ: per-channel scaling that protects weights on channels with large activations (p.2, p.16). Scale search $\mathbf s=\mathbf s_X^{\alpha}$ (AWQ paper Eqs. 4-5; `ptq/papers/AWQ.md`).
- SmoothQuant: per-channel scaling that moves quantization difficulty from activations to weights, enabling W8A8 (p.2, p.16). $s_j=\max|X_j|^{\alpha}/\max|W_j|^{1-\alpha}$ (SmoothQuant paper Eq. 4; `ptq/papers/SmoothQuant.md`). The `smoothing_strength` of Fig. 6 (0.8 default, 0.7 for Llama-3.2) is that $\alpha$.
- FP8: the E4M3 float format, 1 sign bit, 4 exponent bits, 3 mantissa bits, largest magnitude 448 (p.17). As configured it is plain rounding of weights and Linear-layer inputs to that grid; no reconstruction is involved.

E4M3 precision (my derivation; [FROM MEMORY] for the exponent bias 7 and for the top code being NaN). A normal value is $(-1)^s\,2^{e-7}(1+m/8)$, so the largest finite value is $2^{8}\times 1.75 = 448$, matching p.17. Spacing inside a binade is $2^{e-7}/8$, so the worst-case relative rounding error is $2^{-4} = 6.25\%$ in every binade of the normal range, independent of magnitude. A symmetric per-tensor INT8 grid has absolute step $\max|x|/127$, hence relative error $\max|x|/(254\,|x|)$. The two are equal at $|x| = \max|x|/15.9$. Below that magnitude FP8 is the more precise grid; above it INT8 is. That is a mechanism by which static per-tensor FP8 tolerates outlier-heavy activation tensors that static INT8 does not. The paper does not make this argument and does not test it.

### Sampling noise (mine; binomial, $n$ from Table 3)

| Task | n | assumed raw p | SE of one score | SE of an unpaired difference |
|---|---|---|---|---|
| ARC-c | 1,172 | 0.60 | 1.43 | 2.02 |
| HellaSwag | 10,003 | 0.80 | 0.40 | 0.57 |
| Winogrande | 1,767 | 0.75 | 1.03 | 1.46 |
| MMLU | 14,042 | 0.65 | 0.40 | 0.57 |
| GSM8K | 1,319 | 0.50 | 1.38 | 1.95 |
| TruthfulQA (treated as an accuracy) | 817 | 0.50 | 1.75 | 2.47 |
| GPQA (normalized) | 448 | 0.30 | 2.89 | 4.08 |
| IFEval | 541 | 0.50 | 2.15 | 3.04 |
| MMLU-PRO (normalized) | 12,032 | 0.35 | 0.48 | 0.68 |
| BBH | 6,511 | 0.50 | 0.62 | 0.88 |
| MuSR (raw, before per-subtask normalization) | 756 | 0.45 | 1.81 | 2.56 |

Combining the rows as independent tasks, a six-task average has a standard error of about 0.5 on Leaderboard-v1 and at least 0.7 on v2, and an unpaired difference of two averages about 0.7 and at least 1.0 (the v2 figure uses the printed MATH size and ignores the MuSR normalization, both of which understate it).

Quantized and FP16 models are scored on the same items, so the true standard error of a delta is below the unpaired figure when their errors are correlated. The table is a yardstick, not a test. The paper reports no standard errors.

## Algorithm

No algorithm box. The evaluation pipeline, reconstructed from Sec. 3 (pp.4-5), Figure 1 (p.2) and App. D (pp.15-18):

```
for model in 12 instruction-tuned Hugging Face checkpoints:
    variants = {FP16}
    variants += GPTQ  W4A16   AutoGPTQ (*)       Vicuna, Gemma x2, Llama-2 x3, Llama-3.1-8B/70B
                      W4A16   llmcompressor (**) Llama-3.1-8B/70B/405B
                      W8A16   llmcompressor (**) Llama-3.1-8B/70B
                      W4A16   AutoRound (***)    Llama-3.2-1B/3B, Llama-3.3-70B
    variants += AWQ   W4A16   AutoAWQ            all 12
    variants += SmoothQuant W8A8 (INT8), llmcompressor: SmoothQuantModifier then GPTQModifier
                                                 Llama-3.1-8B/70B/405B, Llama-3.2-1B/3B
    variants += FP8   W8A8 (E4M3), llmcompressor QuantizationModifier, static per tensor
                                                 same five models
    for v in variants:
        serve on the four-server cluster with vLLM; fall back to HF Accelerate if vLLM cannot run it
        lm-eval, greedy decoding, default seeds:
            LB-v1: ARC-c 25-shot acc_norm, HellaSwag 10-shot acc_norm, TruthfulQA 0-shot mc2,
                   MMLU 5-shot acc, Winogrande 5-shot acc, GSM8k 5-shot acc      -> mean of six
            LB-v2: BBH 3-shot, GPQA 0-shot, IFEval 0-shot, Math-Lvl-5 4-shot,
                   MMLU-PRO 5-shot, MuSR 0-shot -> normalize each -> mean of six
        MT-Bench (FastChat): 80 two-turn questions, GPT-4 single-answer grading
            (reported for FP16, GPTQ W4A16 and AWQ W4A16 only)
    report score and delta against FP16; inspect selected judge decisions by hand
```

Complexity, memory and calibration cost: none given. There is no quantization wall-clock time, GPU memory figure or calibration cost for any method or model, including the 405B runs. The only cost statements are that 405B runs hit a runtime limit of more than 30 days (p.5) and the GPT-4 API fee for MT-Bench (App. C.3, p.13; Table 7).

## Experimental setup

**Models (Sec. 4.4, p.5).** 12 instruction-tuned open models, released June 2023 to December 2024, downloaded from Hugging Face: Vicuna-7B-v1.3, Gemma-2B-it, Gemma-7B-it, Llama-2-7B/13B/70B-Chat, Llama-3.1-8B/70B/405B-it, Llama-3.2-1B/3B-it, Llama-3.3-70B-it. Exact repository IDs are not given.

**Bit widths and tensors.**
- W4A16, weights only: GPTQ and AWQ, all 12 models.
- W8A16, weights only: GPTQ (llmcompressor), Llama-3.1-8B and 70B only.
- W8A8 INT8, weights and activations: SmoothQuant, five models.
- W8A8 FP8-E4M3, weights and activations: FP8, the same five models.
- Nothing below 4 bits. No integer round-to-nearest baseline. No mixed precision.
- KV cache: not quantized in any recipe shown. The paper only remarks that FP8 would halve the KV cache and that vLLM supports an FP8 KV cache (p.6). Whether that feature was on for the FP8 rows is not stated, and nothing measures it.
- The sentence in Sec. 4.4 (p.5) that all models received all four methods does not match the tables: the two 8-bit formats exist for 5 of the 12 models.

**Recipes as printed (App. D.3-D.4, pp.16-18; versions from p.15).**

| Row label | Tool | Configuration | Stated granularity |
|---|---|---|---|
| GPTQ∗ W4A16 | AutoGPTQ 0.7.1 | `BaseQuantizeConfig(bits=4, group_size=128, desc_act=True, sym=True, damp_percent=0.1)` (Fig. 3, p.17) | symmetric, group 128 |
| GPTQ∗∗ W4A16 / W8A16 | llmcompressor 0.3.1 | `GPTQModifier(targets="Linear", ignore=["lm_head"], dampening_frac=0.01, scheme="W4A16" or "W8A16")` (Fig. 5, p.17) | weights of Linear layers inside transformer blocks; symmetric per-channel per the p.17 text, group 128 per the p.16 text |
| GPTQ∗∗∗ W4A16 | Intel AutoRound, version not listed | none printed | not stated |
| AWQ W4A16 | AutoAWQ 0.2.7.post3 | `{"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}` (Fig. 4, p.17) | asymmetric, group 128 |
| SmoothQuant W8A8 | llmcompressor 0.3.1 | default: `[SmoothQuantModifier(smoothing_strength=0.8), GPTQModifier(scheme="W8A8", targets="Linear", ignore=["lm_head"]), GPTQModifier(sequential=True, targets="Linear", scheme="W8A8", ignore=["lm_head"], dampening_frac=0.01, observer="mse")]`; Llama-3.2: `smoothing_strength=0.7` with explicit mappings (q/k/v_proj from input_layernorm; gate/up_proj from post_attention_layernorm; down_proj from up_proj), then `GPTQModifier(sequential=True, targets="Linear", scheme="W8A8", ignore=["lm_head"], dampening_frac=0.01)` (Fig. 6, p.18) | INT8 weights, symmetric per-channel; INT8 activations (p.17) |
| FP8 W8A8 | llmcompressor 0.3.1 | default: weights and input_activations both `num_bits: 8, type: float, strategy: tensor, dynamic: false, symmetric: true`, targets Linear, ignore lm_head; Llama-3.2: `QuantizationModifier(targets="Linear", scheme="FP8", ignore=["lm_head"])` (Fig. 7, p.18) | per-tensor, symmetric, static, E4M3 |

Reading notes on the recipes:
- The row called SmoothQuant is SmoothQuant smoothing followed by GPTQ weight rounding at 8 bits, not SmoothQuant with round-to-nearest (Fig. 6).
- The default SmoothQuant listing contains two GPTQModifier entries in one list. It reads like two alternatives merged; the paper does not explain.
- Only the Llama-3.2 mapping smooths the down_proj input. [FROM MEMORY] llmcompressor's default mappings cover the attention and gate/up inputs only.
- AutoGPTQ uses a symmetric grid and AutoAWQ an asymmetric one, so the two headline weight-only methods do not share a quantizer.
- [FROM MEMORY] `desc_act` is GPTQ's activation-order heuristic (columns handled in order of decreasing Hessian diagonal). [FROM MEMORY] llmcompressor's W4A16 preset is symmetric with group size 128, its W8A16 and W8A8 presets use per-channel weights, and W8A8 quantizes activations dynamically per token. [FROM MEMORY] AutoGPTQ and AutoAWQ leave embeddings and the output head in FP16.
- AutoRound implements SignRound (signed-gradient rounding; this project's SignRound note is the file `ptq/papers/FPTQ.md`, which gives the AutoRound repository as that paper's code). The paper calls its output GPTQ quantization (Table 1 caption p.3; Table 9 caption p.21) without explanation. [FROM MEMORY] AutoRound can export in the AutoGPTQ file format, which may be all that is meant.

**Calibration (Table 9, p.21; dataset notes pp.17-18).** Tool defaults for sample count and length (p.5), with dataset choice varied by tool, method and model (p.17).

| Model(s) | Method (bits) | Dataset | # Samples | Seq. Len. |
|---|---|---|---|---|
| Vicuna-7B-v1.3, Gemma-2B-it, Gemma-7B-it, Llama-2-7B/13B/70B-Chat (each) | GPTQ∗ | Wikitex2 (as printed) | 128 | 2,048 |
| same six | AWQ | mit-han-lab/pile-val-backup | 128 | 512 |
| Llama-3.1-8B-it | FP8 | HuggingFaceH4/ultrachat-200k | 512 | 4,096 |
| Llama-3.1-8B-it | GPTQ∗ | Wikitex2 | 128 | 2,048 |
| Llama-3.1-8B-it | GPTQ∗∗ (4/16) | `LLM_compression_calibration` | 512 | 8,192 |
| Llama-3.1-8B-it | GPTQ∗∗ (8/16) | Random data from vocab of tokenizer | 256 | 8,192 |
| Llama-3.1-8B-it | SmoothQuant | Random data from vocab of tokenizer | 256 | 8,192 |
| Llama-3.1-8B-it | AWQ | mit-han-lab/pile-val-backup | 128 | 512 |
| Llama-3.1-70B-it | FP8 | HuggingFaceH4/ultrachat-200k | 512 | 4,096 |
| Llama-3.1-70B-it | GPTQ∗ | Wikitex2 | 128 | 2,048 |
| Llama-3.1-70B-it | GPTQ∗∗ (4/16) | `LLM_compression_calibration` | 512 | 8,192 |
| Llama-3.1-70B-it | GPTQ∗∗ (8/16) | `LLM_compression_calibration` | 256 | 8,192 |
| Llama-3.1-70B-it | SmoothQuant | `LLM_compression_calibration` | 256 | 8,192 |
| Llama-3.1-70B-it | AWQ | mit-han-lab/pile-val-backup | 128 | 512 |
| Llama-3.1-405B-it | FP8 | HuggingFaceH4/ultrachat-200k | 512 | 4,096 |
| Llama-3.1-405B-it | GPTQ∗∗ (4/16) | `LLM_compression_calibration` | 512 | 8,192 |
| Llama-3.1-405B-it | AWQ | mit-han-lab/pile-val-backup | 128 | 512 |
| Llama-3.2-1B-it, Llama-3.2-3B-it (each) | FP8 | `LLM_compression_calibration` | 512 | 8,192 |
| same two | GPTQ∗∗∗ | NeelNanda/pile-10k | 128 | 512 |
| same two | SmoothQuant | `LLM_compression_calibration` | 512 | 8,192 |
| same two | AWQ | NeelNanda/pile-10k | 128 | 512 |
| Llama-3.3-70B-it | GPTQ∗∗∗ | NeelNanda/pile-10k | 128 | 512 |
| Llama-3.3-70B-it | AWQ | mit-han-lab/pile-val-backup | 128 | 512 |

- Dataset notes (pp.17-18): WikiText2 is AutoGPTQ's default; pile-val-backup is the AWQ default, a subset of the Pile; UltraChat 200k is a filtered subset of UltraChat with 200k dialogues; `LLM_compression_calibration` is 10k samples extracted from Open-Platypus; the random set is 256 sequences of 8,192 tokens drawn uniformly from the model vocabulary; pile-10k is AutoRound's default.
- **Table 9 has no row for SmoothQuant on Llama-3.1-405B**, the one configuration that collapses.
- AWQ on Llama-3.2 is listed with AutoRound's default dataset, not AutoAWQ's. The paper does not say whether those AWQ checkpoints came from AutoAWQ.
- Calibration seeds are not given. The authors put any study of calibration data out of scope (p.17).

**Baselines and where their numbers come from.** The only baseline is the FP16 version of each model, measured by the authors in the same environment (p.11). No number is taken from another paper or from the public leaderboards.

**Benchmarks (Table 3, p.11).**

| Type | Dataset | # Tasks | # Test Samples | Ability | Metric |
|---|---|---|---|---|---|
| CommonSenseQA | ARC-Challenge | 1 | 1,172 | Primary School Knowledge, ICL | Accuracy |
| CommonSenseQA | HellaSwag | 1 | 10,003 | Knowledge, ICL | Accuracy |
| CommonSenseQA | Winogrande | 1 | 1,767 | Knowledge, ICL | Accuracy |
| Complex Knowledge and Language Understanding | MMLU | 57 | 14,042 | Knowledge, ICL | Accuracy |
| same | GPQA | 3 | 448 | PhD-Lvl Knowledge | Accuracy |
| same | MMLU-PRO | 13 | 12,032 | Expert-Lvl Knowledge, ICL | Accuracy |
| same | BBH | 23 | 6,511 | Knowledge, Algorithmic Reasoning, Language Understanding, ICL | Accuracy |
| same | MuSR | 3 | 756 | Reasoning, CoT | Accuracy |
| Instruction Following | IFEval | 1 | 541 | Rigorousness, IF | Strict Accuracy |
| Hallucination | TruthfulQA | 38 | 817 | Truthfulness | Multi-True (MC2) |
| Mathematics | GSM8K | 1 | 1,319 | Mathematical Reasoning, CoT | Strict-Match |
| Mathematics | MATH-Lvl-5 | 7 | 12,000 | Mathematical Reasoning, CoT | Exact-Match |
| Dialogue | MT-Bench | 8 | 80 | Conversation Quality | Score (0-10) |

- Protocol details (pp.15-16): few-shot counts and metrics as in the pseudocode. IFEval is 0-shot strict accuracy at instance and prompt level ([FROM MEMORY] the leaderboard averages the two; the paper does not say how they are combined). GPQA uses four answer choices, MMLU-PRO ten. MuSR has three subtasks.
- [FROM MEMORY] Table 3's sample counts may not be the number of items actually scored: lm-eval scores HellaSwag and Winogrande on validation splits (10,042 and 1,267 items; 10,003 and 1,767 are the unlabeled test-split sizes), and the Level-5 test subset of MATH has roughly 1.3k problems, not 12,000.
- MT-Bench: GPT-4 judge, single-answer grading, eight categories (p.11). 80 questions over eight categories is 10 per category if split evenly (mine; [FROM MEMORY] that is the MT-Bench design). The GPT-4 version is not given.
- Decoding: greedy in lm-eval and in vLLM (p.15). Seeds: lm-eval defaults (p.15).

**Hardware (p.4; Figure 1, p.2).** Four servers: H100-80G x8, A100-80G x4, RTX 6000-48G x4, A6000-48G x4, joined as a multi-node cluster with vLLM (Figure 1 also shows Ray and Accelerate). FP8-E4M3 is natively supported on NVIDIA Hopper and Ada Lovelace (p.16). Which backend (vLLM or Accelerate) produced which row is not recorded.

## Results

Scores are percentages for Leaderboard-v1 and normalized scores for Leaderboard-v2. Parentheses hold the printed delta against FP16, with the printed arrow. Storage is the paper's nominal column.

### Table 1 (p.3): Llama families, Open LLM Leaderboard-v1

Columns: ARC-c 25-shot `acc_norm`, GSM8k 5-shot `acc`, HellaSwag 10-shot `acc_norm`, MMLU 5-shot `acc`, TruthfulQA 0-shot `mc2`, Winogrande 5-shot `acc`. ∗ AutoGPTQ, ∗∗ llmcompressor, ∗∗∗ AutoRound.

| Model | Method | W/A | Storage (GB) | ARC-c | GSM8k | HellaSwag | MMLU | TruthfulQA | Winogrande | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama-2-7B-Chat | FP16 | 16 / 16 | 14 | 53.16 | 21.91 | 78.92 | 47.24 | 45.32 | 72.13 | 53.11 |
| Llama-2-7B-Chat | GPTQ∗ | 4 / 16 | 3.5 | 51.28 (↓1.88) | 13.87 (↓8.04) | 72.17 (↓6.75) | 43.10 (↓4.14) | 44.12 (↓1.20) | 71.27 (↓0.86) | 49.30 (↓3.81) |
| Llama-2-7B-Chat | AWQ | 4 / 16 | 3.5 | 52.47 (↓0.69) | 19.63 (↓2.28) | 78.13 (↓0.79) | 45.34 (↓1.90) | 44.28 (↓1.04) | 71.19 (↓0.94) | 51.84 (↓1.27) |
| Llama-2-13B-Chat | FP16 | 16 / 16 | 26 | 58.87 | 35.55 | 82.45 | 53.55 | 43.95 | 75.29 | 58.28 |
| Llama-2-13B-Chat | GPTQ∗ | 4 / 16 | 6.5 | 57.51 (↓1.36) | 32.22 (↓3.33) | 81.35 (↓1.10) | 52.36 (↓1.19) | 41.74 (↓2.21) | 75.76 (↑0.47) | 56.82 (↓1.46) |
| Llama-2-13B-Chat | AWQ | 4 / 16 | 6.5 | 57.94 (↓0.93) | 34.79 (↓0.76) | 81.58 (↓0.87) | 53.76 (↑0.21) | 43.64 (↓0.31) | 74.90 (↓0.39) | 57.77 (↓0.51) |
| Llama-2-70B-Chat | FP16 | 16 / 16 | 140 | 66.30 | 50.64 | 85.61 | 63.18 | 52.76 | 80.50 | 66.50 |
| Llama-2-70B-Chat | GPTQ∗ | 4 / 16 | 35 | 62.88 (↓3.42) | 50.27 (↓0.37) | 84.98 (↓0.63) | 61.57 (↓1.61) | 51.13 (↓1.63) | 79.32 (↓1.18) | 65.03 (↓1.47) |
| Llama-2-70B-Chat | AWQ | 4 / 16 | 35 | 65.27 (↓1.03) | 48.14 (↓2.50) | 85.29 (↓0.32) | 62.65 (↓0.53) | 52.75 (↓0.01) | 79.87 (↓0.63) | 65.66 (↓0.84) |
| Llama-3.1-8B-it | FP16 | 16 / 16 | 16 | 60.24 | 76.65 | 80.21 | 68.10 | 54.03 | 76.16 | 69.23 |
| Llama-3.1-8B-it | FP8 | 8 / 8 | 8 | 61.52 (↑1.28) | 74.75 (↓1.90) | 80.12 (↓0.09) | 68.52 (↑0.42) | 53.81 (↓0.22) | 77.43 (↑1.27) | 69.36 (↑0.13) |
| Llama-3.1-8B-it | GPTQ∗ | 4 / 16 | 4 | 61.43 (↑1.19) | 72.33 (↓4.32) | 78.36 (↓1.85) | 66.85 (↓1.25) | 53.60 (↓0.43) | 75.22 (↓0.94) | 67.97 (↓1.26) |
| Llama-3.1-8B-it | GPTQ∗∗ | 4 / 16 | 4 | 59.81 (↓0.43) | 69.98 (↓6.67) | 78.53 (↓1.68) | 66.07 (↓2.03) | 50.45 (↓3.58) | 76.64 (↑0.48) | 66.91 (↓2.32) |
| Llama-3.1-8B-it | GPTQ∗∗ | 8 / 16 | 8 | 61.01 (↑0.77) | 75.81 (↓0.84) | 80.27 (↓0.06) | 68.21 (↑0.11) | 54.03 (0.00) | 77.19 (↑1.03) | 69.42 (↑0.19) |
| Llama-3.1-8B-it | SmoothQuant | 8 / 8 | 8 | 60.75 (↑0.51) | 76.12 (↓0.53) | 80.08 (↓0.13) | 68.22 (↑0.12) | 53.85 (↓0.18) | 77.11 (↑0.95) | 69.36 (↑0.13) |
| Llama-3.1-8B-it | AWQ | 4 / 16 | 4 | 58.53 (↓1.71) | 73.39 (↓3.26) | 79.10 (↓1.11) | 66.26 (↓1.84) | 51.87 (↓2.16) | 75.37 (↓0.79) | 67.42 (↓1.81) |
| Llama-3.1-70B-it | FP16 | 16 / 16 | 140 | 69.54 | 88.70 | 86.74 | 82.30 | 59.85 | 85.40 | 78.76 |
| Llama-3.1-70B-it | FP8 | 8 / 8 | 70 | 69.45 (↓0.09) | 88.25 (↓0.45) | 86.69 (↓0.05) | 82.02 (↓0.28) | 59.80 (↓0.05) | 85.08 (↓0.32) | 78.55 (↓0.21) |
| Llama-3.1-70B-it | GPTQ∗ | 4 / 16 | 35 | 69.80 (↑0.26) | 89.54 (↑0.84) | 86.28 (↓0.46) | 81.40 (↓0.90) | 59.37 (↓0.48) | 84.69 (↓0.71) | 78.51 (↓0.25) |
| Llama-3.1-70B-it | GPTQ∗∗ | 4 / 16 | 35 | 69.97 (↑0.43) | 89.76 (↑1.06) | 86.26 (↓0.48) | 81.97 (↓0.33) | 58.74 (↓1.11) | 84.53 (↓0.87) | 78.54 (↓0.22) |
| Llama-3.1-70B-it | GPTQ∗∗ | 8 / 16 | 70 | 69.03 (↓0.51) | 87.95 (↓0.75) | 86.29 (↓0.45) | 82.17 (↓0.13) | 58.94 (↓0.91) | 84.53 (↓0.87) | 78.15 (↓0.61) |
| Llama-3.1-70B-it | SmoothQuant | 8 / 8 | 70 | 70.05 (↑0.51) | 88.55 (↓0.15) | 86.56 (↓0.18) | 82.10 (↓0.20) | 60.39 (↑0.54) | 85.24 (↓0.16) | 78.82 (↑0.06) |
| Llama-3.1-70B-it | AWQ | 4 / 16 | 35 | 69.80 (↑0.26) | 90.83 (↑2.13) | 86.18 (↓0.56) | 81.33 (↓0.97) | 59.68 (↓0.17) | 84.37 (↓1.03) | 78.70 (↓0.06) |
| Llama-3.1-405B-it | FP16 | 16 / 16 | 810 | 73.72 | 94.84 | 88.40 | 83.98 | 65.42 | 85.00 | 81.89 |
| Llama-3.1-405B-it | FP8 | 8 / 8 | 405 | 73.12 (↓0.60) | 95.38 (↑0.54) | 88.32 (↓0.08) | 85.91 (↑1.93) | 64.79 (↓0.63) | 85.63 (↑0.63) | 82.19 (↑0.30) |
| Llama-3.1-405B-it | GPTQ∗∗ | 4 / 16 | 202.5 | 72.10 (↓1.62) | 94.24 (↓0.60) | 88.17 (↓0.23) | 85.79 (↑1.81) | 64.80 (↓0.62) | 85.48 (↑0.48) | 81.76 (↓0.13) |
| Llama-3.1-405B-it | SmoothQuant | 8 / 8 | 405 | 72.01 (↓1.71) | 92.72 (↓2.12) | 87.53 (↓0.87) | 73.28 (↓10.70) | 65.19 (↓0.23) | 85.95 (↑0.95) | 79.45 (↓2.44) |
| Llama-3.1-405B-it | AWQ | 4 / 16 | 202.5 | 73.98 (↑0.26) | 94.84 (0.00) | 88.04 (↓0.36) | 85.71 (↑1.73) | 64.25 (↓1.17) | 86.35 (↑1.35) | 82.20 (↑0.31) |
| Llama-3.2-1B-it | FP16 | 16 / 16 | 2 | 42.06 | 33.36 | 59.62 | 45.44 | 43.82 | 62.59 | 47.81 |
| Llama-3.2-1B-it | FP8 | 8 / 8 | 1 | 41.98 (↓0.08) | 34.04 (↑0.68) | 59.20 (↓0.42) | 45.38 (↓0.06) | 43.18 (↓0.64) | 62.67 (↑0.08) | 47.74 (↓0.07) |
| Llama-3.2-1B-it | GPTQ∗∗∗ | 4 / 16 | 0.5 | 34.90 (↓7.16) | 8.04 (↓25.32) | 43.14 (↓16.48) | 40.20 (↓5.24) | 41.92 (↓1.90) | 57.85 (↓4.74) | 37.67 (↓10.14) |
| Llama-3.2-1B-it | SmoothQuant | 8 / 8 | 0.5 | 42.06 (0.00) | 33.13 (↓0.23) | 59.51 (↓0.11) | 45.19 (↓0.25) | 43.40 (↓0.42) | 61.48 (↓1.11) | 47.46 (↓0.35) |
| Llama-3.2-1B-it | AWQ | 4 / 16 | 0.5 | 38.48 (↓3.58) | 17.97 (↓15.39) | 53.82 (↓5.80) | 40.51 (↓4.39) | 42.61 (↓1.21) | 59.12 (↓3.47) | 42.09 (↓5.72) |
| Llama-3.2-3B-it | FP16 | 16 / 16 | 6 | 52.13 | 64.52 | 73.08 | 59.59 | 47.79 | 69.61 | 61.45 |
| Llama-3.2-3B-it | FP8 | 8 / 8 | 3 | 51.37 (↓0.76) | 63.31 (↓1.21) | 73.04 (↓0.04) | 59.74 (↑0.15) | 49.98 (↑0.19) | 69.14 (↓0.47) | 61.10 (↓0.35) |
| Llama-3.2-3B-it | GPTQ∗∗∗ | 4 / 16 | 1.5 | 50.26 (↓1.87) | 60.20 (↓4.32) | 71.19 (↓1.89) | 57.90 (↓1.69) | 49.52 (↓0.27) | 68.75 (↓0.86) | 59.64 (↓1.81) |
| Llama-3.2-3B-it | SmoothQuant | 8 / 8 | 1.5 | 51.37 (↓0.76) | 63.76 (↓0.76) | 72.61 (↓0.47) | 56.69 (↑0.10) | 49.72 (↓0.07) | 69.61 (0.00) | 61.13 (↓0.32) |
| Llama-3.2-3B-it | AWQ | 4 / 16 | 1.5 | 50.51 (↓1.62) | 61.41 (↓3.11) | 71.27 (↓1.81) | 58.94 (↓0.65) | 49.03 (↓0.76) | 67.4 (↓2.21) | 59.76 (↓1.69) |
| Llama-3.3-70B-it | FP16 | 16 / 16 | 140 | 71.67 | 90.83 | 86.39 | 82.20 | 60.90 | 83.98 | 79.33 |
| Llama-3.3-70B-it | GPTQ∗∗∗ | 4 / 16 | 35 | 69.71 (↓1.96) | 89.39 (↓1.44) | 85.58 (↓0.81) | 81.63 (↓0.57) | 61.25 (↑0.35) | 84.21 (↑0.23) | 78.63 (↓0.70) |
| Llama-3.3-70B-it | AWQ | 4 / 16 | 35 | 70.82 (↓0.85) | 88.17 (↓2.66) | 85.73 (↓0.66) | 81.45 (↓0.75) | 60.82 (↓0.08) | 83.98 (0.00) | 78.50 (↓0.83) |

### Table 2 (p.4): Llama families, Open LLM Leaderboard-v2

Columns: BBH 3-shot, GPQA 0-shot, IFEval 0-shot, Math-Lvl-5 4-shot, MMLU-PRO 5-shot, MuSR 0-shot.

| Model | Method | W/A | Storage (GB) | BBH | GPQA | IFEval | Math-Lvl-5 | MMLU-PRO | MuSR | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama-2-7B-Chat | FP16 | 16 / 16 | 14 | 12.23 | 1.59 | 35.31 | 1.93 | 11.04 | 8.89 | 11.83 |
| Llama-2-7B-Chat | GPTQ∗ | 4 / 16 | 3.5 | 7.96 (↓4.27) | 0.85 (↓0.74) | 30.59 (↓4.72) | 1.43 (↓0.50) | 7.58 (↓3.46) | 3.73 (↓5.16) | 8.69 (↓3.14) |
| Llama-2-7B-Chat | AWQ | 4 / 16 | 3.5 | 10.78 (↓1.45) | 3.54 (↑1.95) | 31.57 (↓3.74) | 1.81 (↓0.12) | 7.75 (↓3.29) | 10.62 (↑1.73) | 11.01 (↓0.82) |
| Llama-2-13B-Chat | FP16 | 16 / 16 | 26 | 16.87 | 4.03 | 37.45 | 1.56 | 15.36 | 10.00 | 14.21 |
| Llama-2-13B-Chat | GPTQ∗ | 4 / 16 | 6.5 | 16.92 (↑0.05) | 4.27 (↑0.24) | 33.40 (↓4.05) | 2.21 (↑0.65) | 15.44 (↑0.08) | 8.30 (↓1.70) | 13.42 (↓0.79) |
| Llama-2-13B-Chat | AWQ | 4 / 16 | 6.5 | 16.54 (↓0.33) | 6.96 (↑2.93) | 33.28 (↓4.17) | 1.80 (↑0.24) | 15.57 (↑0.21) | 10.39 (↑0.39) | 14.09 (↓0.12) |
| Llama-2-70B-Chat | FP16 | 16 / 16 | 140 | 29.42 | 6.72 | 44.11 | 2.64 | 25.01 | 6.32 | 19.04 |
| Llama-2-70B-Chat | GPTQ∗ | 4 / 16 | 35 | 25.80 (↓3.62) | 5.25 (↓1.47) | 41.52 (↓2.59) | 3.27 (↑0.63) | 23.87 (↓1.14) | 7.06 (↑0.74) | 17.80 (↓1.24) |
| Llama-2-70B-Chat | AWQ | 4 / 16 | 35 | 28.63 (↓0.79) | 6.72 (0.00) | 42.89 (↓1.22) | 1.95 (↓0.69) | 24.44 (↓0.57) | 5.56 (↓0.76) | 18.37 (↓0.67) |
| Llama-3.1-8B-it | FP16 | 16 / 16 | 16 | 30.11 | 6.23 | 50.09 | 11.69 | 30.90 | 8.88 | 22.98 |
| Llama-3.1-8B-it | FP8 | 8 / 8 | 8 | 29.20 (↓0.91) | 5.49 (↓0.74) | 49.16 (↓0.93) | 12.01 (↑0.32) | 30.92 (↑0.02) | 6.95 (↓1.93) | 22.29 (↓0.69) |
| Llama-3.1-8B-it | GPTQ∗ | 4 / 16 | 4 | 25.86 (↓4.25) | 7.20 (↑0.97) | 47.95 (↓2.14) | 9.49 (↓2.20) | 29.60 (↓1.30) | 6.03 (↓2.85) | 21.02 (↓1.96) |
| Llama-3.1-8B-it | GPTQ∗∗ | 4 / 16 | 4 | 25.83 (↓4.28) | 6.72 (↑0.49) | 44.81 (↓5.28) | 8.85 (↓2.84) | 28.16 (↓2.74) | 10.58 (↑1.70) | 20.83 (↓2.15) |
| Llama-3.1-8B-it | GPTQ∗∗ | 8 / 16 | 8 | 29.97 (↓0.14) | 6.23 (0.00) | 50.53 (↑0.44) | 11.94 (↑0.25) | 31.19 (↑0.29) | 7.80 (↓1.08) | 22.94 (↓0.04) |
| Llama-3.1-8B-it | SmoothQuant | 8 / 8 | 8 | 30.19 (↑0.08) | 2.56 (↓3.67) | 50.25 (↑0.16) | 12.77 (↑1.08) | 30.75 (↓0.15) | 8.12 (↓0.76) | 22.44 (↓0.54) |
| Llama-3.1-8B-it | AWQ | 4 / 16 | 4 | 25.73 (↓4.38) | 5.98 (↓0.25) | 47.97 (↓2.12) | 10.02 (↓1.67) | 29.08 (↓1.82) | 6.74 (↓2.14) | 20.92 (↓2.06) |
| Llama-3.1-70B-it | FP16 | 16 / 16 | 140 | 55.90 | 16.48 | 75.48 | 28.68 | 48.00 | 19.32 | 40.64 |
| Llama-3.1-70B-it | FP8 | 8 / 8 | 70 | 55.54 (↓0.36) | 16.24 (↓0.24) | 75.75 (↑0.27) | 28.92 (↑0.24) | 47.84 (↓0.16) | 19.35 (↑0.03) | 40.61 (↓0.03) |
| Llama-3.1-70B-it | GPTQ∗ | 4 / 16 | 35 | 53.65 (↓2.25) | 17.70 (↑1.22) | 73.26 (↓2.22) | 27.26 (↓1.42) | 47.49 (↓0.51) | 20.33 (↑1.01) | 39.95 (↓0.69) |
| Llama-3.1-70B-it | GPTQ∗∗ | 4 / 16 | 35 | 55.79 (↓0.11) | 14.04 (↓2.44) | 72.71 (↓2.77) | 26.16 (↓2.52) | 46.97 (↓1.03) | 16.93 (↓2.39) | 38.77 (↓1.87) |
| Llama-3.1-70B-it | GPTQ∗∗ | 8 / 16 | 70 | 54.79 (↓1.11) | 2.81 (↓13.67) | 66.66 (↓8.82) | 29.06 (↑0.38) | 47.56 (↓0.44) | 20.42 (↑1.10) | 36.88 (↓3.76) |
| Llama-3.1-70B-it | SmoothQuant | 8 / 8 | 70 | 55.06 (↓0.84) | 16.24 (↓0.24) | 74.78 (↓0.70) | 27.90 (↓0.78) | 47.20 (↓0.80) | 20.32 (↑1.00) | 40.25 (↓0.39) |
| Llama-3.1-70B-it | AWQ | 4 / 16 | 35 | 54.08 (↓1.82) | 16.48 (0.00) | 75.15 (↓0.33) | 27.85 (↓0.83) | 47.07 (↓0.93) | 21.69 (↑2.37) | 40.39 (↓0.25) |
| Llama-3.1-405B-it | FP16 | 16 / 16 | 810 | 66.81 | 26.25 | 76.18 | 37.06 | 60.01 | 19.86 | 47.70 |
| Llama-3.1-405B-it | FP8 | 8 / 8 | 405 | 65.22 (↓1.59) | 27.37 (↑1.22) | 72.44 (↓3.74) | 35.86 (↓1.20) | 59.67 (↓0.34) | 17.83 (↓2.03) | 46.42 (↓1.28) |
| Llama-3.1-405B-it | GPTQ∗∗ | 4 / 16 | 202.5 | 66.21 (↓0.60) | 23.57 (↓2.68) | 72.90 (↓3.28) | 34.74 (↓2.32) | 59.11 (↓0.90) | 18.92 (↓0.94) | 45.91 (↓1.79) |
| Llama-3.1-405B-it | SmoothQuant | 8 / 8 | 405 | 54.46 (↓12.35) | 16.73 (↓9.52) | 70.34 (↓5.84) | 35.01 (↓2.05) | 18.24 (↓41.77) | 18.60 (↓1.26) | 35.56 (↓12.14) |
| Llama-3.1-405B-it | AWQ | 4 / 16 | 202.5 | 65.50 (↓1.31) | 26.50 (↑0.25) | 47.52 (↓28.66) | 38.13 (↑1.07) | 58.63 (↓1.38) | 19.69 (↓0.17) | 42.66 (↓5.04) |
| Llama-3.2-1B-it | FP16 | 16 / 16 | 2 | 8.32 | 1.34 | 41.61 | 4.20 | 10.60 | 3.70 | 11.63 |
| Llama-3.2-1B-it | FP8 | 8 / 8 | 1 | 8.83 (↑0.51) | 1.59 (↑0.25) | 43.18 (↑1.57) | 3.51 (↓0.69) | 10.28 (↓0.32) | 3.49 (↓0.21) | 11.81 (↑0.18) |
| Llama-3.2-1B-it | GPTQ∗∗∗ | 4 / 16 | 0.5 | 3.98 (↓4.34) | 0.85 (↓0.49) | 25.60 (↓16.01) | 0.30 (↓3.90) | 6.72 (↓3.88) | 1.86 (↓1.84) | 6.55 (↓5.08) |
| Llama-3.2-1B-it | SmoothQuant | 8 / 8 | 0.5 | 8.22 (↓0.10) | 4.03 (↑2.69) | 41.68 (↑0.07) | 3.25 (↓0.95) | 10.17 (↓0.43) | 3.27 (↓0.43) | 11.77 (↑0.14) |
| Llama-3.2-1B-it | AWQ | 4 / 16 | 0.5 | 5.21 (↓3.11) | 4.27 (↑2.93) | 31.21 (↓10.40) | 1.56 (↓2.64) | 7.61 (↓2.99) | 2.84 (↓0.86) | 8.78 (↓2.85) |
| Llama-3.2-3B-it | FP16 | 16 / 16 | 6 | 20.77 | 7.69 | 53.56 | 11.20 | 22.24 | 6.92 | 20.40 |
| Llama-3.2-3B-it | FP8 | 8 / 8 | 3 | 21.00 (↑0.23) | 7.69 (0.00) | 53.32 (↓0.24) | 9.78 (↓1.42) | 21.99 (↓0.25) | 7.30 (↑0.38) | 20.18 (↓0.22) |
| Llama-3.2-3B-it | GPTQ∗∗∗ | 4 / 16 | 1.5 | 18.82 (↓1.95) | 5.98 (↓1.71) | 52.81 (↓0.75) | 8.05 (↓3.14) | 19.31 (↓2.93) | 4.19 (↓2.73) | 18.19 (↓2.21) |
| Llama-3.2-3B-it | SmoothQuant | 8 / 8 | 1.5 | 21.01 (↑0.24) | 9.65 (↓1.96) | 53.96 (↑0.40) | 9.58 (↓1.62) | 21.83 (↓0.41) | 6.07 (↓0.85) | 20.35 (↓0.05) |
| Llama-3.2-3B-it | AWQ | 4 / 16 | 1.5 | 19.45 (↓1.32) | 8.18 (↑0.49) | 51.5 (↓2.06) | 8.3 (↓2.9) | 20.79 (↓1.45) | 7.19 (↓0.27) | 19.23 (↓1.17) |
| Llama-3.3-70B-it | FP16 | 16 / 16 | 140 | 56.78 | 30.40 | 69.03 | 30.95 | 49.78 | 22.28 | 43.20 |
| Llama-3.3-70B-it | GPTQ∗∗∗ | 4 / 16 | 35 | 52.48 (↓4.31) | 28.94 (↓1.46) | 65.71 (↓3.32) | 28.55 (↓2.40) | 48.24 (↓1.54) | 21.38 (↓0.90) | 40.88 (↓2.32) |
| Llama-3.3-70B-it | AWQ | 4 / 16 | 35 | 55.89 (↓0.89) | 28.69 (↓1.71) | 69.61 (↑0.58) | 29.42 (↓1.53) | 48.57 (↓1.21) | 20.67 (↓1.61) | 42.14 (↓1.06) |

### Table 4 (p.12, Appendix B): Vicuna and Gemma, Leaderboard-v1

| Model | Method | W/A | Storage (GB) | ARC-c | GSM8k | HellaSwag | MMLU | TruthfulQA | Winogrande | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Vicuna-7B-v1.3 | FP16 | 16 / 16 | 14 | 51.28 | 13.34 | 77.36 | 47.21 | 47.01 | 71.03 | 51.21 |
| Vicuna-7B-v1.3 | GPTQ∗ | 4 / 16 | 3.5 | 46.84 (↓4.44) | 10.31 (↓3.03) | 75.06 (↓2.30) | 43.54 (↓3.67) | 44.18 (↓2.83) | 69.06 (↓1.97) | 48.17 (↓3.04) |
| Vicuna-7B-v1.3 | AWQ | 4 / 16 | 3.5 | 51.20 (↓0.08) | 12.74 (↓0.60) | 76.63 (↓0.73) | 46.34 (↓0.87) | 46.65 (↓0.36) | 71.35 (↑0.32) | 50.82 (↓0.39) |
| Gemma-2B-it | FP16 | 16 / 16 | 4 | 44.03 | 4.01 | 63.01 | 36.92 | 45.76 | 61.48 | 42.54 |
| Gemma-2B-it | GPTQ∗ | 4 / 16 | 1 | 44.28 (↑0.25) | 3.10 (↓0.91) | 61.76 (↓1.25) | 37.21 (↑0.29) | 46.31 (↑0.55) | 60.14 (↓1.34) | 42.13 (↓0.41) |
| Gemma-2B-it | AWQ | 4 / 16 | 1 | 42.74 (↓1.29) | 1.66 (↓2.35) | 60.98 (↓2.03) | 36.21 (↓0.71) | 45.18 (↓0.58) | 59.66 (↓1.82) | 41.07 (↓1.47) |
| Gemma-7B-it | FP16 | 16 / 16 | 14 | 51.54 | 27.45 | 72.06 | 51.62 | 47.05 | 64.72 | 52.41 |
| Gemma-7B-it | GPTQ∗ | 4 / 16 | 3.5 | 51.02 (↓0.52) | 25.62 (↓1.83) | 70.75 (↓1.31) | 51.21 (↓0.41) | 47.11 (↑0.06) | 66.29 (↑1.57) | 52.00 (↓0.41) |
| Gemma-7B-it | AWQ | 4 / 16 | 3.5 | 50.43 (↓1.11) | 25.85 (↓1.60) | 71.27 (↓0.79) | 51.14 (↓0.48) | 46.11 (↓0.94) | 66.37 (↑1.65) | 51.86 (↓0.55) |

### Table 5 (p.12, Appendix B): Vicuna and Gemma, Leaderboard-v2

| Model | Method | W/A | Storage (GB) | BBH | GPQA | IFEval | Math-Lvl-5 | MMLU-PRO | MuSR | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Vicuna-7B-v1.3 | FP16 | 16 / 16 | 14 | 12.26 | 2.08 | 26.13 | 1.61 | 10.03 | 5.72 | 9.64 |
| Vicuna-7B-v1.3 | GPTQ∗ | 4 / 16 | 3.5 | 7.61 (↓4.65) | 0.12 (↓1.96) | 28.07 (↑1.94) | 0.79 (↓0.82) | 6.40 (↓3.63) | 3.85 (↓1.87) | 7.81 (↓1.83) |
| Vicuna-7B-v1.3 | AWQ | 4 / 16 | 3.5 | 10.65 (↓1.61) | 0.61 (↓1.47) | 22.90 (↓3.23) | 0.82 (↓0.79) | 8.52 (↓1.51) | 3.15 (↓2.57) | 7.78 (↓1.86) |
| Gemma-2B-it | FP16 | 16 / 16 | 4 | 4.67 | 6.72 | 27.02 | 2.01 | 6.23 | 4.82 | 8.58 |
| Gemma-2B-it | GPTQ∗ | 4 / 16 | 1 | 4.16 (↓0.51) | 6.72 (0.00) | 28.76 (↑1.74) | 1.38 (↓0.63) | 5.94 (↓0.29) | 4.81 (↓0.01) | 8.63 (↓0.05) |
| Gemma-2B-it | AWQ | 4 / 16 | 1 | 4.96 (↑0.29) | 3.79 (↓2.93) | 29.02 (↑2.00) | 1.39 (↓0.62) | 5.69 (↓0.54) | 3.92 (↓0.90) | 8.13 (↓0.45) |
| Gemma-7B-it | FP16 | 16 / 16 | 14 | 15.89 | 3.54 | 35.68 | 2.65 | 14.55 | 17.00 | 14.89 |
| Gemma-7B-it | GPTQ∗ | 4 / 16 | 3.5 | 13.51 (↓2.38) | 9.65 (↑6.11) | 35.56 (↓0.12) | 1.92 (↓0.73) | 13.66 (↓0.89) | 18.26 (↑1.26) | 15.43 (↑0.54) |
| Gemma-7B-it | AWQ | 4 / 16 | 3.5 | 15.63 (↓0.26) | 6.23 (↑2.69) | 36.39 (↑0.71) | 2.40 (↓0.25) | 13.76 (↓0.79) | 15.73 (↓1.27) | 15.02 (↑0.13) |

### Table 6 (p.19, Appendix C.1): MT-Bench by category

FP16 rows are scores; GPTQ and AWQ rows are differences from FP16, as printed.

| Model | Method | Writing | Roleplay | Reasoning | Math | Coding | Extraction | STEM | Humanities | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Vicuna-7B-v1.3 | FP16 | 8.10 | 7.45 | 4.65 | 2.30 | 3.55 | 5.00 | 7.83 | 9.10 | 6.00 |
| Vicuna-7B-v1.3 | GPTQ | -0.05 | -0.50 | +0.20 | -0.40 | -0.95 | +0.45 | -0.53 | -0.55 | -0.29 |
| Vicuna-7B-v1.3 | AWQ | +0.20 | +0.30 | +0.70 | +0.75 | -1.00 | -0.55 | +0.07 | -0.20 | +0.03 |
| Gemma-2B-it | FP16 | 6.67 | 5.90 | 2.75 | 1.75 | 2.40 | 4.45 | 6.05 | 7.10 | 4.63 |
| Gemma-2B-it | GPTQ | -0.42 | -0.20 | +0.30 | +0.55 | -0.65 | +0.15 | -0.25 | -0.32 | -0.10 |
| Gemma-2B-it | AWQ | -0.70 | +0.45 | -0.05 | +0.05 | -0.75 | -0.65 | +0.30 | -0.25 | -0.20 |
| Gemma-7B-it | FP16 | 6.97 | 6.60 | 5.00 | 3.70 | 3.75 | 5.90 | 7.05 | 8.93 | 5.99 |
| Gemma-7B-it | GPTQ | +0.11 | -0.60 | -0.15 | -1.10 | -0.70 | +0.35 | -0.13 | -1.18 | -0.43 |
| Gemma-7B-it | AWQ | -0.09 | -0.70 | -0.35 | -0.90 | -0.40 | -0.40 | +0.05 | -0.03 | -0.36 |
| Llama-2-7B-Chat | FP16 | 8.43 | 7.85 | 5.00 | 2.50 | 3.10 | 6.62 | 8.97 | 9.85 | 6.54 |
| Llama-2-7B-Chat | GPTQ | -0.43 | -0.55 | -0.50 | +0.10 | -0.65 | -1.27 | -0.82 | -1.42 | -0.69 |
| Llama-2-7B-Chat | AWQ | +0.87 | -0.45 | +0.05 | +0.30 | -0.60 | +0.63 | -0.02 | -0.15 | +0.08 |
| Llama-2-13B-Chat | FP16 | 8.90 | 7.80 | 6.15 | 2.50 | 4.20 | 8.10 | 8.88 | 9.85 | 7.05 |
| Llama-2-13B-Chat | GPTQ | +0.50 | -0.50 | -0.90 | +0.65 | -0.75 | -1.00 | +0.30 | 0.00 | -0.22 |
| Llama-2-13B-Chat | AWQ | -0.12 | -0.25 | 0.00 | +0.50 | -0.60 | -0.75 | +0.05 | +0.05 | -0.14 |
| Llama-2-70B-Chat | FP16 | 9.25 | 7.80 | 6.35 | 4.05 | 3.74 | 7.40 | 8.95 | 9.90 | 7.18 |
| Llama-2-70B-Chat | GPTQ | +0.05 | +0.03 | +0.10 | -0.80 | +0.06 | 0.00 | -0.25 | 0.00 | -0.10 |
| Llama-2-70B-Chat | AWQ | -0.18 | +0.80 | -0.95 | +0.15 | -0.34 | +0.20 | -0.40 | -0.28 | -0.13 |
| Llama-3.1-8B-it | FP16 | 9.35 | 9.15 | 4.60 | 6.60 | 6.40 | 8.62 | 8.45 | 9.95 | 7.89 |
| Llama-3.1-8B-it | GPTQ | -0.25 | -1.25 | -0.05 | +0.50 | -1.15 | +0.03 | +0.73 | -0.55 | -0.25 |
| Llama-3.1-8B-it | AWQ | -0.60 | +0.10 | +1.45 | -0.95 | +0.05 | -0.82 | +1.17 | 0.00 | +0.05 |
| Llama-3.1-70B-it | FP16 | 9.65 | 9.50 | 7.58 | 7.65 | 8.14 | 9.70 | 9.93 | 9.99 | 9.02 |
| Llama-3.1-70B-it | GPTQ | -0.15 | -0.70 | +0.22 | -0.35 | +0.16 | +0.05 | -0.13 | -0.02 | -0.12 |
| Llama-3.1-70B-it | AWQ | +0.10 | 0.00 | +0.67 | +0.10 | -0.19 | -0.20 | +0.02 | -0.04 | +0.06 |
| Llama-3.1-405B-it | FP16 | 9.80 | 9.55 | 8.00 | 7.15 | 8.60 | 10.00 | 9.95 | 9.93 | 9.12 |
| Llama-3.1-405B-it | GPTQ | -0.12 | 0.00 | +0.30 | -0.23 | -0.06 | -0.10 | 0.00 | +0.02 | -0.02 |
| Llama-3.1-405B-it | AWQ | 0.00 | -0.05 | +0.50 | -0.30 | +0.20 | -0.30 | 0.00 | +0.07 | +0.02 |
| Llama-3.2-1B-it | FP16 | 7.05 | 6.35 | 2.40 | 3.80 | 3.40 | 4.15 | 6.15 | 8.50 | 5.22 |
| Llama-3.2-1B-it | GPTQ | -1.30 | -0.30 | +1.00 | -1.10 | -0.24 | +1.10 | -0.50 | -1.45 | -0.34 |
| Llama-3.2-1B-it | AWQ | -0.35 | +0.70 | +0.95 | -0.32 | -0.25 | -0.60 | -0.07 | -0.50 | -0.05 |
| Llama-3.2-3B-it | FP16 | 8.90 | 8.40 | 3.90 | 5.25 | 5.85 | 8.10 | 7.80 | 8.65 | 7.11 |
| Llama-3.2-3B-it | GPTQ | -0.70 | -0.50 | +0.55 | -0.05 | -0.73 | -0.75 | -1.00 | +0.10 | -0.39 |
| Llama-3.2-3B-it | AWQ | -0.05 | -0.45 | +1.65 | +0.40 | -0.40 | +0.05 | -0.25 | -0.45 | +0.06 |
| Llama-3.3-70B-it | FP16 | 9.00 | 9.60 | 8.45 | 8.60 | 8.32 | 9.65 | 9.45 | 10.00 | 9.13 |
| Llama-3.3-70B-it | GPTQ | 0.00 | 0.00 | +0.60 | -0.65 | -0.62 | -0.20 | +0.20 | -0.10 | -0.09 |
| Llama-3.3-70B-it | AWQ | +0.05 | -0.30 | +0.10 | -0.25 | -1.02 | -0.05 | -0.05 | -0.05 | -0.19 |

### Table 7 (p.20, Appendix C.2): MT-Bench by turn, and GPT-4 API cost

T1 and T2 are the first and second turn. Both quantized columns are W4/A16. The caption says ∗ marks AutoGPTQ. Cost is the GPT-4 fee for running MT-Bench on one model; printed with a dollar sign.

| Model | FP16 T1 | FP16 T2 | FP16 Avg. | GPTQ∗ T1 | GPTQ∗ T2 | GPTQ∗ Avg. | AWQ T1 | AWQ T2 | AWQ Avg. | API cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| Vicuna-7B-v1.3 | 6.69 | 5.30 | 6.00 | 6.11 | 5.30 | 5.71 | 6.56 | 5.50 | 6.03 | 4.96 |
| Gemma-2B-it | 5.09 | 4.18 | 4.63 | 5.03 | 4.03 | 4.53 | 4.68 | 4.19 | 4.43 | 4.47 |
| Gemma-7B-it | 6.89 | 5.09 | 5.99 | 6.40 | 4.73 | 5.56 | 6.34 | 4.93 | 5.63 | 4.47 |
| Llama-2-7B-Chat | 7.12 | 5.96 | 6.54 | 6.67 | 4.99 | 5.85 | 6.86 | 6.38 | 6.62 | 5.80 |
| Llama-2-13B-Chat | 7.34 | 6.75 | 7.05 | 7.29 | 6.38 | 6.83 | 7.38 | 6.44 | 6.91 | 5.85 |
| Llama-2-70B-Chat | 7.28 | 7.13 | 7.18 | 7.21 | 6.95 | 7.08 | 7.29 | 6.83 | 7.05 | 7.47 |
| Llama-3.1-8B-it | 8.17 | 7.61 | 7.89 | 7.89 | 7.39 | 7.64 | 8.52 | 7.36 | 7.94 | 5.49 |
| Llama-3.1-70B-it | 9.24 | 8.80 | 9.02 | 9.04 | 8.76 | 8.90 | 9.25 | 8.90 | 9.08 | 5.87 |
| Llama-3.1-405B-it | 9.29 | 8.95 | 9.12 | 9.28 | 8.88 | 9.10 | 9.24 | 9.04 | 9.14 | 5.56 |
| Llama-3.2-1B-it | 5.71 | 4.74 | 5.22 | 5.50 | 4.27 | 4.88 | 5.56 | 4.78 | 5.17 | 5.06 |
| Llama-3.2-3B-it | 7.58 | 6.64 | 7.11 | 7.29 | 6.15 | 6.72 | 7.46 | 6.88 | 7.17 | 4.99 |
| Llama-3.3-70B-it | 9.14 | 9.13 | 9.13 | 9.13 | 8.95 | 9.04 | 9.01 | 8.86 | 8.94 | 5.70 |

### Table 8 (p.20, Appendix C.6): MT-Bench on base (not instruction-tuned) models

| Model | Turn | FP16 | GPTQ (W4/A16) | AWQ (W4/A16) | Cost (as printed) |
|---|---|---|---|---|---|
| Llama-2-7B | 1 | 1.25 | 1.29 | 1.23 | 9.24 × 3 |
| Llama-2-7B | 2 | 1.06 | 1.00 | 1.06 | |
| Llama-2-7B | Avg. | 1.16 | 1.14 | 1.14 | |
| Llama-2-13B | 1 | 1.41 | 1.45 | 1.39 | 9.24 × 3 |
| Llama-2-13B | 2 | 1.04 | 1.01 | 1.05 | |
| Llama-2-13B | Avg. | 1.23 | 1.23 | 1.22 | |

Base models score near the bottom of the scale with or without quantization, so the authors advise using MT-Bench only on chat-tuned models (p.15).

### Figure 2 (p.7)

Radar chart of category-wise MT-Bench scores for Llama-3.3-70B, Llama-3.2-3B and Llama-3.1-405B, each as FP16, GPTQ and AWQ (nine traces, radial axis 4 to 10). I did not read values off it; the same numbers are in Table 6.

### MT-Bench cost (App. C.3, p.13)

Between 4 and 7 US dollars per model, about 200 in total. The twelve per-model fees in Table 7 sum to 65.69, which is 197.07 if each of the three variants costs the listed amount (mine).

### Qualitative cases (App. C.4-C.5, pp.13-15), all Llama-3.2-3B-it

| Case | Variant | Turn 1 (authors' label, GPT-4 score) | Turn 2 |
|---|---|---|---|
| Reasoning riddle: coloured buildings are described, where is the White House (p.13) | FP16 | correct, 6/10 | generally correct, 2/10 |
| same | W4A16 GPTQ | correct, but one passage repeated 11 times, 1/10 | wrong, 1/10 |
| same | W4A16 AWQ | correct, 10/10 | correct, 10/10 |
| Reasoning riddle: how many brothers does David have (p.14) | FP16 | wrong, 2/10 | wrong, 2/10 |
| same | W4A16 AWQ | wrong, 10/10 | wrong, 10/10 |
| STEM: satellite in circular orbit slows down, what happens to radius and period (p.15) | FP16 | correct, 1/10 | single turn shown |
| same | W4A16 GPTQ | correct, 2/10 | single turn shown |

- The authors' reading (pp.13-15): the judge rewards concise answers, penalises verbosity and repetition, and sometimes ignores the reference answer and grades by its own reasoning. For the David question they note the reference depends on David's gender, and that the judge appears to assume a different gender on different evaluations.
- (mine) In the satellite case the FP16 answer is labelled correct, yet its quoted summary says the period decreases, which disagrees with the reference (radius and period both increase). The question is also physically ambiguous: for circular orbits $v=\sqrt{GM/r}$ supports the reference, while a satellite that loses speed in place drops to a lower orbit, which is the judge's reading. The case shows reference ambiguity as much as judge error.

### The paper's claims per research question, with checks against the tables

**RQ1 (p.5).**
- Claim: 4-bit Llama-2-13B (6.5 GB) beats FP16 Llama-2-7B (14 GB) on most tasks, except TruthfulQA and IFEval, read as quantization harming alignment and instruction adherence. Check (mine): AWQ 13B wins 5 of 6 v1 tasks and 4 of 6 v2 tasks; GPTQ∗ 13B the same counts. On TruthfulQA the FP16 13B (43.95) is already below the FP16 7B (45.32), so that exception belongs to the models, not to quantization. IFEval is a real quantization effect: FP16 13B 37.45 against 7B 35.31, 4-bit 13B 33.40 and 33.28.
- Claim: 4-bit Llama-3.1-405B (202.5 GB) beats FP16 Llama-3.1-70B (140 GB) except on IFEval. Check: AWQ wins all six v1 tasks and five of six v2 tasks (IFEval 47.52 against 75.48); GPTQ∗∗ loses IFEval and MuSR on v2. The quantized model is 1.45 times larger, so this is not an equal-memory comparison.
- Claim: 4-bit 405B still beats FP16 Llama-3.3-70B. Check: yes on v1 (82.20 and 81.76 against 79.33). On v2 GPTQ∗∗ does (45.91 against 43.20) and AWQ does not (42.66).
- Claim: SmoothQuant Llama-3.2-3B beats FP16 Llama-3.2-1B by 13.32 (v1) and 8.72 (v2). Arithmetic confirmed (61.13 minus 47.81; 20.35 minus 11.63). But an 8-bit 3B model is 3 GB by the paper's own FP8 row, larger than the 2 GB FP16 1B. The equal-or-smaller-memory rows are the 4-bit 3B models at 1.5 GB: AWQ 59.76 / 19.23 and GPTQ∗∗∗ 59.64 / 18.19, still 11.8 to 12.0 points ahead on v1 and 6.6 to 7.6 on v2 (mine).

**RQ2 (pp.5-6).**
- Claim: weight-only and weight-plus-activation methods mostly perform alike; the exception is SmoothQuant on 405B, 10.86 points below FP8 on the v2 average (46.42 minus 35.56, confirmed). The cause offered is that SmoothQuant was designed for models up to OPT-175B. That is conjecture: there are no activation statistics, no per-layer error, no strength sweep.
- Claim: for 1B and 3B, SmoothQuant's average drop is under 1 point. Confirmed.
- Claim: AWQ consistently beats GPTQ on overall scores. See the digest below; it does not hold consistently.
- Claim: AutoGPTQ and llmcompressor implementations of GPTQ differ notably, with AutoGPTQ the steadier. The two runs also differ in calibration data, sample count, sequence length and damping, so implementation is not isolated.
- Claim: FP8 is effective at every size, is faster on H100 and RTX 6000 Ada, and halves the KV cache. Accuracy is measured; latency, throughput and KV-cache size are not.

**RQ3 (p.6).**
- Claim: GPTQ at 4 bits degrades in ways perplexity alone does not show. The paper reports no perplexity for any model, so this is not tested here.
- Claim: Llama-3.2-1B loses 25.32 on GSM8k and 16.01 on IFEval at 4 bits; more with GPTQ than AWQ; 8-bit formats may be needed at 1B. Confirmed from Tables 1-2 (the GPTQ row here is AutoRound).
- Claim: GPTQ 8-bit is +2.51 (v1) and +2.11 (v2) over 4-bit on Llama-3.1-8B, but at 70B 4-bit beats 8-bit by 1.89. Arithmetic confirmed; the 1.89 is the v2 gap (38.77 against 36.88), the v1 gap is 0.39. The reversal comes from two tasks, GPQA (2.81 against 14.04) and IFEval (66.66 against 72.71). On the other four v2 tasks the 8-bit model is ahead by 1.50 (mean 37.96 against 36.46; mine).
- Claim: at 70B across Llama-2, 3.1 and 3.3, AWQ consistently beats GPTQ. True for five of six averages; on Llama-3.3-70B v1 GPTQ∗∗∗ is ahead (78.63 against 78.50).

**RQ4 (p.6).**
- Claim: tasks regarded as hard (GSM8K, MMLU, Math-Lvl-5) do not consistently drop the most; AWQ leaves MMLU largely unchanged; easier tasks (ARC-c, TruthfulQA, Winogrande) sometimes lose more than 3 points; small models are especially weak on GSM8K. Check (mine): GSM8k is the single most degraded v1 task in 15 of the 26 four-bit weight-only rows, and has the largest mean loss. The claim holds for MMLU and Math-Lvl-5, not for GSM8K. Math-Lvl-5 and GPQA sit near the floor for small models (Llama-2-7B FP16: 1.93 and 1.59), so they cannot drop far in absolute points. No difficulty measure is defined.

**RQ5 (pp.6-7; App. C).**
- Claim: Coding and STEM fall the most; Reasoning rises by about 1 point; concise answers are rewarded and quantized models answer more concisely. Check: see the MT-Bench digest. Coding is confirmed. STEM is not. The Reasoning rise averages 0.27.
- Claim: second-turn losses are more visible; AWQ usually beats GPTQ; the 4-bit 405B scores about the same as FP16 Llama-3.3-70B on MT-Bench (9.10 and 9.14 against 9.13, confirmed).

### Digests computed from the printed tables (mine)

**AWQ against GPTQ on averages.** All values are printed; the arrangement is mine.

| Model | LB-v1 Avg: AWQ vs GPTQ | LB-v2 Avg: AWQ vs GPTQ | MT-Bench Avg: AWQ vs GPTQ |
|---|---|---|---|
| Vicuna-7B-v1.3 | 50.82 vs 48.17∗ | 7.78 vs 7.81∗ | 6.03 vs 5.71 |
| Gemma-2B-it | 41.07 vs 42.13∗ | 8.13 vs 8.63∗ | 4.43 vs 4.53 |
| Gemma-7B-it | 51.86 vs 52.00∗ | 15.02 vs 15.43∗ | 5.63 vs 5.56 |
| Llama-2-7B-Chat | 51.84 vs 49.30∗ | 11.01 vs 8.69∗ | 6.62 vs 5.85 |
| Llama-2-13B-Chat | 57.77 vs 56.82∗ | 14.09 vs 13.42∗ | 6.91 vs 6.83 |
| Llama-2-70B-Chat | 65.66 vs 65.03∗ | 18.37 vs 17.80∗ | 7.05 vs 7.08 |
| Llama-3.1-8B-it | 67.42 vs 67.97∗ / 66.91∗∗ | 20.92 vs 21.02∗ / 20.83∗∗ | 7.94 vs 7.64 |
| Llama-3.1-70B-it | 78.70 vs 78.51∗ / 78.54∗∗ | 40.39 vs 39.95∗ / 38.77∗∗ | 9.08 vs 8.90 |
| Llama-3.1-405B-it | 82.20 vs 81.76∗∗ | 42.66 vs 45.91∗∗ | 9.14 vs 9.10 |
| Llama-3.2-1B-it | 42.09 vs 37.67∗∗∗ | 8.78 vs 6.55∗∗∗ | 5.17 vs 4.88 |
| Llama-3.2-3B-it | 59.76 vs 59.64∗∗∗ | 19.23 vs 18.19∗∗∗ | 7.17 vs 6.72 |
| Llama-3.3-70B-it | 78.50 vs 78.63∗∗∗ | 42.14 vs 40.88∗∗∗ | 8.94 vs 9.04 |

- A GPTQ variant has the higher average on 4 of 12 models for v1 (Gemma-2B, Gemma-7B, Llama-3.1-8B with AutoGPTQ, Llama-3.3-70B), 5 of 12 for v2 (Vicuna, Gemma-2B, Gemma-7B, Llama-3.1-8B with AutoGPTQ, 405B) and 3 of 12 on MT-Bench (Gemma-2B, Llama-2-70B, Llama-3.3-70B).
- Per task, AWQ beats the first-listed GPTQ variant in 44 of 72 v1 cells and 49 of 72 v2 cells.
- Median absolute average gap between AWQ and the first-listed GPTQ variant: 0.59 (v1) and 0.62 (v2). The gap between two GPTQ tools on the same model reaches 1.06 (8B, v1) and 1.18 (70B, v2), with per-task gaps up to 4.55 (8B MuSR, 6.03 against 10.58) and 3.66 (70B GPQA, 17.70 against 14.04). Tool-to-tool variation is as large as the method-to-method variation the paper interprets.
- The large AWQ leads sit in three places: Llama-2-7B and Vicuna-7B against AutoGPTQ calibrated on WikiText2, and Llama-3.2-1B against AutoRound.

**Which task loses most at 4 bits.** 26 four-bit weight-only rows per leaderboard (12 AWQ, 14 GPTQ). Mean printed delta over the 12 models; for GPTQ the first-listed variant per model.

| LB-v1 | ARC-c | GSM8k | HellaSwag | MMLU | TruthfulQA | Winogrande |
|---|---|---|---|---|---|---|
| AWQ mean delta | -1.03 | -2.70 | -1.32 | -0.93 | -0.73 | -0.66 |
| GPTQ mean delta | -1.88 | -4.39 | -2.92 | -1.55 | -0.88 | -0.82 |
| rows where it is the largest loss | 5 | 15 | 0 | 2 | 2 | 2 |

| LB-v2 | BBH | GPQA | IFEval | Math-Lvl-5 | MMLU-PRO | MuSR |
|---|---|---|---|---|---|---|
| AWQ mean delta | -1.42 | +0.41 | -4.39 | -0.89 | -1.36 | -0.51 |
| GPTQ mean delta | -2.76 | -0.16 | -2.96 | -1.40 | -1.70 | -1.25 |
| rows where it is the largest loss | 8 | 2 | 11 | 3 | 0 | 2 |

- The AWQ IFEval mean is -2.18 without the 405B cell (47.52, a loss of 28.66).
- 24 of 156 four-bit v1 cells and 31 of 156 v2 cells are printed as increases over FP16.

**8-bit rows, printed average deltas (v1 / v2).**

| Model | FP8 | SmoothQuant | GPTQ∗∗ W8A16 |
|---|---|---|---|
| Llama-3.1-8B-it | ↑0.13 / ↓0.69 | ↑0.13 / ↓0.54 | ↑0.19 / ↓0.04 |
| Llama-3.1-70B-it | ↓0.21 / ↓0.03 | ↑0.06 / ↓0.39 | ↓0.61 / ↓3.76 |
| Llama-3.1-405B-it | ↑0.30 / ↓1.28 | ↓2.44 / ↓12.14 | not run |
| Llama-3.2-1B-it | ↓0.07 / ↑0.18 | ↓0.35 / ↑0.14 | not run |
| Llama-3.2-3B-it | ↓0.35 / ↓0.22 | ↓0.32 / ↓0.05 | not run |

- Outside 405B, SmoothQuant and FP8 averages differ by at most 0.36, and SmoothQuant is ahead in four of the eight comparisons, behind in three, tied in one.
- The 405B SmoothQuant loss is concentrated in knowledge multiple-choice tasks: MMLU-PRO 18.24 (↓41.77), BBH 54.46 (↓12.35), MMLU 73.28 (↓10.70), GPQA 16.73 (↓9.52). GSM8k (↓2.12), Math-Lvl-5 (↓2.05), MuSR (↓1.26), HellaSwag (↓0.87) and Winogrande (↑0.95) are close to FP16. Without MMLU the v1 average is 80.68 against 81.48 for FP16.
- The 405B AWQ loss on v2 (↓5.04) is one cell, IFEval. On the other five tasks AWQ averages 41.69 against 42.00 for FP16 and 40.51 for GPTQ∗∗.

**MT-Bench (Tables 6-7).**

| Category | Writing | Roleplay | Reasoning | Math | Coding | Extraction | STEM | Humanities |
|---|---|---|---|---|---|---|---|---|
| mean delta, 24 configs | -0.151 | -0.205 | +0.266 | -0.140 | -0.482 | -0.193 | -0.063 | -0.304 |
| mean delta, GPTQ | -0.230 | -0.422 | +0.139 | -0.240 | -0.523 | -0.099 | -0.198 | -0.456 |
| mean delta, AWQ | -0.072 | +0.013 | +0.393 | -0.039 | -0.442 | -0.287 | +0.072 | -0.152 |
| configs with a decrease | 15 | 15 | 7 | 13 | 20 | 14 | 13 | 17 |
| configs with an increase | 7 | 6 | 16 | 11 | 4 | 9 | 9 | 4 |
| times among a config's three largest losses | 7 | 8 | 2 | 10 | 16 | 12 | 5 | 11 |

- Coding is the clear loser. STEM has the smallest mean change of the eight categories (-0.063), and AWQ's STEM mean is positive. For the three Figure 2 models the STEM deltas (GPTQ / AWQ) are 0.00 / 0.00 (405B), -1.00 / -0.25 (3B) and +0.20 / -0.05 (Llama-3.3-70B).
- Reasoning rises in 16 of 24 configurations. The mean change over all 24 is +0.27, and +0.62 over the six configurations of the Figure 2 models. Four configurations reach +0.95 or more.
- The appendix counts Reasoning improving in 9 of 12 models and names Coding, Humanities and Extraction as appearing 16, 12 and 10 times among the three largest losses (p.12). My recount gives Coding 16, Extraction 12, Humanities 11; ties and zero deltas make the count depend on convention. For Reasoning I get 8 of 12 for GPTQ, 8 of 12 for AWQ, 6 with both, 10 with either.
- GPTQ lowers the MT-Bench average in 12 of 12 models. AWQ raises it in 6 of 12.
- Turn effect: mean delta for GPTQ is -0.225 in turn 1 and -0.292 in turn 2, with the turn-2 loss larger in 8 of 12 models. For AWQ it is -0.116 and -0.016, with the turn-2 loss larger in only 4 of 12.
- Leverage of single questions: with 10 questions and two turns per category, one judgment is 1/20 of a category score. The White House case moved the AWQ judgments from 6 and 2 to 10 and 10 (+0.60 on the category mean); the David case from 2 and 2 to 10 and 10 (+0.80). These two questions supply 1.40 of the printed +1.65 Reasoning gain of Llama-3.2-3B AWQ, and the authors themselves classify the second as a misjudgment.

### Printed anomalies (mine; every table cell below was confirmed against the rendered page)

- Table 1, Llama-3.2-3B FP16 TruthfulQA is printed 47.79. All four deltas in that column and the FP16 average 61.45 are consistent with 49.79.
- Table 1, Llama-3.2-3B SmoothQuant MMLU is printed 56.69 (↑0.10). The delta and the row average 61.13 are consistent with 59.69.
- Table 1, Llama-3.2-1B AWQ MMLU 40.51 (↓4.39): the difference from 45.44 is 4.93; the row average agrees with 40.51.
- Table 1, Llama-3.1-8B GPTQ∗∗ 8/16 HellaSwag 80.27 (↓0.06): 80.27 is above the FP16 value 80.21.
- Table 2, Llama-3.1-405B FP8 GPQA 27.37 (↑1.22): the difference from 26.25 is 1.12; delta and row average agree with 27.47.
- Table 2, Llama-3.2-3B SmoothQuant GPQA 9.65 (↓1.96) and AWQ MuSR 7.19 (↓0.27): both are increases over FP16 (7.69 and 6.92).
- Table 5, Gemma-2B GPTQ Avg 8.63 (↓0.05): above the FP16 average 8.58.
- Tables 1-2 storage: SmoothQuant 8/8 is listed at 0.5 GB (Llama-3.2-1B) and 1.5 GB (3B), while FP8 8/8 for the same models is 1 and 3 GB.
- Table 7: three averages differ from the mean of their two turns (Llama-2-7B GPTQ 5.85 against 5.83; Llama-2-70B FP16 7.18 against 7.205; 405B GPTQ 9.10 against 9.08). Table 6 agrees with the printed averages.
- Table 7's caption attributes every GPTQ column to AutoGPTQ, but Tables 1, 2 and 9 contain no AutoGPTQ variant for 405B, Llama-3.2-1B/3B or Llama-3.3-70B. Which GPTQ checkpoint was judged for those four models is unclear.
- Sec. 4.4 (p.5) says the original 405B model was not measured because of runtime; Tables 1, 2, 6 and 7 all print FP16 rows for 405B.
- p.17 text gives llmcompressor GPTQ a 10% damping factor; Fig. 5 on the same page shows `dampening_frac=0.01`.
- p.16 gives group size 128 for GPTQ in both tools; p.17 describes llmcompressor GPTQ as symmetric per-channel.
- App. A (p.11) says 12 datasets are summarized in Table 3, which has 13 rows; it gives MMLU-PRO 14 topics where Table 3 has 13 tasks.
- Related work (p.3-4) describes Xu et al. 2024 as a study of multilingual evaluation; the cited title (p.9) is about safety evaluation of compression.

## Ablations and sensitivity

There is no designed ablation. Six comparisons in the tables act as sensitivity evidence, all confounded as noted.

1. **GPTQ tool, same nominal W4A16 (Tables 1-2).** Llama-3.1-8B: AutoGPTQ 67.97 / 21.02, llmcompressor 66.91 / 20.83. Llama-3.1-70B: 78.51 / 39.95 against 78.54 / 38.77. Confounds: calibration set (WikiText2 128 x 2,048 against `LLM_compression_calibration` 512 x 8,192), damping (0.1 against 0.01), and grid description.
2. **Weight bits, GPTQ∗∗ W8A16 against W4A16.** 8B: +2.51 / +2.11 for 8 bits. 70B: -0.39 / -1.89. Calibration differs within each pair: at 8B the 8-bit run used random vocabulary tokens and the 4-bit run real text; at 70B the sample counts are 256 and 512 (Table 9).
3. **INT8 against FP8 at W8A8.** Equivalent up to 70B, divergent at 405B (digest above). The 405B SmoothQuant calibration is unreported.
4. **Model size at W4A16, printed average deltas (v1 / v2).** AWQ: 1B ↓5.72 / ↓2.85; 3B ↓1.69 / ↓1.17; 8B ↓1.81 / ↓2.06; Llama-3.1-70B ↓0.06 / ↓0.25; Llama-3.3-70B ↓0.83 / ↓1.06; 405B ↑0.31 / ↓5.04. GPTQ: 1B ↓10.14 / ↓5.08 (AutoRound); 3B ↓1.81 / ↓2.21 (AutoRound); 8B ↓1.26 / ↓1.96 (AutoGPTQ) and ↓2.32 / ↓2.15 (llmcompressor); Llama-3.1-70B ↓0.25 / ↓0.69 and ↓0.22 / ↓1.87; Llama-3.3-70B ↓0.70 / ↓2.32 (AutoRound); 405B ↓0.13 / ↓1.79. Llama-2 with AWQ: 7B ↓1.27 / ↓0.82, 13B ↓0.51 / ↓0.12, 70B ↓0.84 / ↓0.67; with GPTQ∗: ↓3.81 / ↓3.14, ↓1.46 / ↓0.79, ↓1.47 / ↓1.24. The trend with size is real at the 1B end and not monotone above it.
5. **Dialogue turn (Table 7).** Larger second-turn loss for GPTQ, not for AWQ (digest above).
6. **Instruction tuning (Table 8).** Base Llama-2 models score 1.14 to 1.23 on MT-Bench regardless of quantization.

Not varied anywhere: calibration set with method held fixed, calibration size, seed, group size, symmetric against asymmetric grid, SmoothQuant strength, static against dynamic activation ranges, any bit width below 4.

## Limitations

### Stated by the authors

- The original 405B model and some GPTQ configurations for 405B were not run because runtime would exceed 30 days (p.5).
- Calibration-data effects are acknowledged to matter and are left out of scope (p.17).
- The GPT-4 judge misgrades, particularly math and reasoning answers; reference-guided judging reduces but does not remove this (p.7, pp.14-15). Near the 10-point ceiling the judge cannot separate models, and a more sensitive metric or a better judge is needed (p.7). Close MT-Bench scores should not be treated as definitive (p.12).
- Method choice changes the size of the loss, so conclusions from a single task are unsafe (p.6).
- MT-Bench is uninformative for models that are not chat-tuned (p.15).
- Accuracy can change with package versions (p.15). The Accelerate fallback is described as slower but more comparable than vLLM (p.5); I read that as conceding that the backend affects scores.
- There is no limitations section. The Ethical Statement says there are no ethical issues (p.8).

### Mine

**Unmatched comparisons.**
- AWQ and GPTQ are never compared on equal terms. They differ in grid (asymmetric against symmetric), calibration set and length (Pile 128 x 512 against WikiText2 128 x 2,048, or other pairs), and tool. For Llama-3.2 and 3.3 the row labelled GPTQ comes from AutoRound, a different algorithm.
- The calibration set changes with method, bit width and model (Table 9), including random tokens for two 8-bit rows of the 8B model only. No row pair isolates one factor.
- The SmoothQuant row is SmoothQuant plus GPTQ. FP8 is static per-tensor rounding. So the INT8 and FP8 rows differ in number format, in whether weights get reconstruction, and in calibration data.
- [FROM MEMORY, unverified] The per-model recipes and calibration choices in Figs 5-7 and Table 9 resemble those published on Neural Magic's quantized checkpoints on Hugging Face. The paper does not say whether any quantized checkpoint was downloaded instead of produced by the authors; if some were, the variation in Table 9 is inherited, not chosen.

**No variance.**
- One run per cell, greedy decoding, default seeds, no confidence intervals or significance tests. Several test sets are small (GPQA 448, IFEval 541, MuSR 756, TruthfulQA 817). By the yardstick above, the typical difference the paper interprets between methods (median average gap about 0.6) is no larger than one standard error of a difference of averages.
- 15% to 20% of four-bit cells are increases over FP16, which is what noise of this size produces.
- MT-Bench category scores rest on about 20 judgments each. Two questions explain 1.40 of the largest Reasoning gain.

**Claims the tables do not support.**
- AWQ consistently beating GPTQ (p.2, p.6): a GPTQ variant wins the average on 4, 5 and 3 of 12 models on v1, v2 and MT-Bench.
- Appendix B's summary that AWQ loses less than GPTQ on Vicuna and Gemma (p.12): in Tables 4-5 GPTQ has the better average in five of the six model-leaderboard cells.
- FP8 as the most reliable format at all sizes (p.2): it was run on 5 of 12 models, it is indistinguishable from SmoothQuant on four of them, and it loses 1.28 on the 405B v2 average (IFEval ↓3.74, MuSR ↓2.03, BBH ↓1.59).
- STEM as one of the two most damaged MT-Bench categories (abstract, p.6): its mean change is the smallest of the eight, and it is among a configuration's three largest losses only 5 times in 24.
- A Reasoning gain of about 1 point (p.7): the mean over the 24 configurations is +0.27.
- Appendix C.1's statement that the largest declines are in Math, Coding and Reasoning (p.12) contradicts the Reasoning gains reported in the same paragraph. Its statement that Llama-3.3-70B scores notably higher in all eight categories is false for Writing (9.00, below four other models), Coding, Extraction and STEM, where Llama-3.1-405B is higher.
- Appendix C.2's statement that large models do not show Reasoning gains (p.12): Llama-3.1-70B, 405B and Llama-3.3-70B gain under both methods in Table 6.
- Second-turn losses being more noticeable (p.7): true for GPTQ, not for AWQ.
- The conclusion that weight-only quantization does better at 405B (p.7): true against SmoothQuant only; FP8 matches or beats both weight-only methods on the v2 average.
- The conclusion that task difficulty has little effect (p.7): GSM8K, which the authors class as hard, is the most damaged v1 task in 15 of 26 rows.
- 4-bit beating 8-bit at 70B (p.6): two tasks out of twelve.
- Quantization degrading TruthfulQA in the 13B against 7B comparison (p.5): the FP16 13B is already lower.
- The related-work claim that no earlier study covers this size range with Llama-3.1 (p.4) sits beside a citation of Kurtic et al. 2024 (p.3), which this project's `BF16Tradeoffs.md` records as evaluating Llama-3.1 8B, 70B and 405B in FP8, INT8 and INT4.

**Evaluation scope.**
- No perplexity is reported, so the paper cannot show that task metrics reveal what perplexity hides. It is the opposite of a perplexity-only evaluation, and equally one-sided.
- MT-Bench covers W4A16 only. RQ5 says nothing about FP8 or INT8.
- "Difficulty" is never operationalised. Absolute point drops on normalized scores favour tasks that sit near the floor.
- Leaderboard tasks are multiple-choice or short-answer. The only open-ended benchmark is MT-Bench with an unspecified GPT-4 version. There is no code-execution, long-context or multilingual benchmark.
- Instruction-tuned checkpoints only; base models appear only in Table 8.

**Unexplained outliers treated as findings.**
- 405B SmoothQuant (v2 ↓12.14), 405B AWQ IFEval (↓28.66) and 70B GPTQ∗∗ W8A16 GPQA (↓13.67) are each single runs with no rerun and no diagnosis. Two of them carry headline conclusions (RQ2, RQ3).

**Calibration and test overlap.**
- No evaluation set is used for calibration, and calibration uses no labels, so there is no direct leakage.
- Unexamined: `LLM_compression_calibration` is drawn from Open-Platypus (p.18). [FROM MEMORY] Open-Platypus is assembled from reasoning and STEM instruction datasets with a filter against benchmark test questions. Any effect would be domain match with BBH, MMLU or math tasks, and only the llmcompressor rows would have it.
- The W4 rows are calibrated on raw text corpora (WikiText2, Pile) and the Llama-3.1 FP8 rows on dialogue data. The paper does not say whether a chat template was applied to any calibration text, and does not discuss the mismatch between raw text and chat-tuned models.

**Unreported overhead.**
- No latency, throughput or memory measurement, although FP8's speed advantage and KV-cache saving are stated (p.6).
- Storage is nominal and wrong for two rows. No quantization time or hardware per method.

**Provenance gaps.** Checkpoint IDs, AutoRound version and settings, the 405B SmoothQuant calibration, the backend per row, and the GPT-4 judge version are all missing. The number of table typos (see "Printed anomalies") suggests the tables were assembled by hand (my inference).

## Relation to other work in this project

- **`BF16Tradeoffs.md` (Kurtic et al., cited here on p.3).** The closest study and a direct dispute. That note records Kurtic et al. citing "Lee et al. 2024b" and rejecting three of its findings. By first author, model set and the numbers quoted, that reference is an earlier version of this paper (my identification; the note does not give the reference title). The three findings: AWQ over GPTQ at 4 bits (attributed there to untuned hyperparameters; GPTQ is better on their open-ended and coding tasks), a 10-point W8A8-INT loss at 405B on Leaderboard-v2 (they measure 0.7 to 0.8 points: 47.9 against 48.7 for FP8), and W8A8-INT being inferior to FP8 and INT4. They also criticise the absence of open-ended benchmarks and of a full-precision 405B baseline. Version 6 cites Kurtic et al. in related work without answering any of this. It does print FP16 rows for 405B, while its Sec. 4.4 still says the baseline was not run. Numbers side by side for Llama-3.1 on Leaderboard-v2: FP16 here 22.98 / 40.64 / 47.70 for 8B / 70B / 405B against BF16 27.6 / 41.7 / 48.7 there; 405B here FP8 46.42, SmoothQuant 35.56, GPTQ∗∗ 45.91, AWQ 42.66, there FP8 48.7, INT8 47.9, INT4 48.2. Leaderboard-v1 numbers are not comparable because Kurtic et al. use Meta's generation-style prompts. On academic benchmarks their own Table 1 has AWQ slightly ahead of GPTQ too (8B v2 27.40 against 26.53), so the two papers agree on leaderboards and disagree on what that implies. Recipes differ: their FP8 is dynamic per-token with no calibration data, this paper's is static per-tensor with calibration (Fig. 7, Table 9). Their W8A8-INT recipe is GPTQ weights with dynamic per-token activations, with SmoothQuant added only at 70B; at 8B and 405B they use no smoothing (per that note). This paper labels all five sizes SmoothQuant and prints one default recipe that contains a smoothing step with strength 0.8 (Fig. 6). So the 405B disagreement has a concrete candidate cause: smoothing applied, untuned, to a model where the other group found it unnecessary.
- **`EvaluatingQuantizedLLMs.md` (Li et al., cited here on pp.1, 3, 11).** That study uses round-to-nearest across weights, activations and KV cache down to 2 bits; this one uses calibrated methods at 4 and 8 bits on newer and larger models. Both find a quantized larger model beating a smaller FP16 one, and both find small models fragile on GSM8K. A warning from putting the two side by side (mine): the FP16 MT-Bench scores for the same chat models differ by 1 to 2 points. Li et al. report turn-1 / turn-2 scores of 5.31 / 4.14, 5.72 / 5.05 and 6.26 / 5.99 for Llama-2-7B/13B/70B-chat and 4.06 / 2.81 and 5.25 / 3.62 for Gemma-2B/7B-it; Table 7 here has 7.12 / 5.96, 7.34 / 6.75, 7.28 / 7.13, 5.09 / 4.18 and 6.89 / 5.09. Absolute MT-Bench levels do not transfer between papers; only within-paper deltas mean anything. Li et al. also show static activation ranges failing at down-projection inputs (W4A8 perplexity 40.78 static against 12.51 dynamic on Llama-2-7B), which bears on the unexplained 405B INT8 result here.
- **`StrategyEvaluation.md` (Jin et al., cited here on pp.1, 3).** Also an evaluation of instruction-tuned models, on one family (Qwen-7B/14B/72B-Chat) with LLM.int8(), GPTQ and SpQR from 8 down to 2 bits, with perplexity, memory and decoding speed measured. Two of its headline claims, as recorded in that note, bear on this paper. It finds perplexity a usable stand-in for benchmark performance of quantized models on most benchmarks, where this paper asserts that perplexity hides 4-bit GPTQ degradation (p.6) without measuring perplexity. It finds that quantization can slow decoding, where this paper asserts FP8 speed gains (p.6) without measuring them. Both agree that a larger quantized model can beat a smaller unquantized one at similar memory.
- **`AWQ.md`.** AWQ's own evidence for beating GPTQ is perplexity at 3 to 4 bits plus MBPP and GSM8K, with a calibration-robustness argument. This paper supplies the broad 4-bit task evaluation the AWQ paper lacks, but it cannot confirm the AWQ claim because its AWQ and GPTQ rows differ in grid and calibration data. It also shows AWQ with a failure AWQ's paper never reports (405B IFEval).
- **`GPTQ.md`.** GPTQ's reference setting is 128 segments of 2,048 tokens and 1% dampening. Here the AutoGPTQ rows use that data size with 10% damping and act-order, and the llmcompressor rows use 512 x 8,192 with 1% damping. The paper treats these as one method.
- **`SmoothQuant.md`.** SmoothQuant needs a per-model migration strength: 0.5 for OPT and BLOOM, 0.75 with token clipping for GLM-130B, 0.8 for LLaMA, 0.6 to 0.9 for later models. This paper uses a fixed 0.8 (0.7 for Llama-3.2) with no search. That is a more specific candidate cause for the 405B collapse than the paper's remark about model size.
- **`FPTQ.md` (which is the SignRound paper).** Establishes that AutoRound is signed-gradient rounding. So this paper's Llama-3.2 and 3.3 "GPTQ" rows are probably SignRound results, and its 1B-scale conclusion about GPTQ (GSM8k ↓25.32) is about a different algorithm.
- **`CalibrationOutliers.md`.** Reports that calibration-set quality, including nonsense text, has little effect on modern models at W4A16 and W8A8. The harmless random-token rows here (8B SmoothQuant ↑0.13 on v1, GPTQ∗∗ W8A16 ↑0.19) fit that, but this paper varies nothing in a controlled way.
- **`TaskStratifiedScaling.md`.** Fits GPTQ accuracy as a function of size, bits, group size and calibration size for memorization, application and reasoning tiers. This paper's RQ3 and RQ4 are the qualitative, multi-method version of the same question, and its data (12 models, fixed group size) could test whether those fitted laws extrapolate to 405B and to 1B.
- **`TranslationEvaluation.md`, `BrokenOnArrival.md`.** Same theme from other angles: outcomes depend on the toolchain and recipe at least as much as on the named algorithm. This paper's two-tool GPTQ comparison is direct evidence.
- **`ReasoningPTQ.md`.** Shows calibration content deciding success at ternary precision. Here, at 4 and 8 bits, calibration content is uncontrolled and its effect cannot be read off.
- **KV-cache notes (`KIVI.md`, `KVQuant.md` and others).** This paper only asserts an FP8 KV-cache saving. It adds no KV-cache evidence.
- **`LLM-int8.md`.** LLM.int8() is described in related work (p.2) and bitsandbytes 0.45.0 is in the package list (p.15), but no bitsandbytes result is reported.

What this paper adds to the project: the only leaderboard-style numbers for four formats on Llama-3.2-1B/3B and Llama-3.3-70B; a second, conflicting data point for 405B; category-level MT-Bench deltas for 24 quantized configurations; and a documented case of how much a named method's score depends on the tool that implements it.

## Open questions and research hooks

1. **Controlled AWQ against GPTQ at W4.** Same calibration set and size, same grid (both symmetric or both asymmetric), same group size, several calibration seeds, on Llama-2-7B-Chat and Llama-3.2-1B. Test: does the GSM8k gap (19.63 against 13.87 on Llama-2-7B) survive? Prediction if the gap is a recipe artefact: it shrinks below one standard error (about 2 points).
2. **Diagnose the 405B INT8 collapse.** Run W8A8 GPTQ with and without the smoothing step (Kurtic et al. report the no-smoothing recipe as near-lossless at 405B), sweep smoothing strength 0.5 to 0.9, add the down_proj mapping used for Llama-3.2, compare static and dynamic activation ranges, and log per-layer activation range and output error. A smaller proxy: find the smallest Llama-3.1 model and setting where MMLU-PRO falls while GSM8k holds, which is the signature in Table 2.
3. **Why knowledge multiple-choice tasks and not generation tasks.** In the 405B SmoothQuant row the loss is in log-likelihood-scored tasks. Hypothesis: 8-bit activation noise perturbs the small logit margins between answer letters but not the argmax of free generation. Test with margin histograms for FP16 and quantized models on MMLU-PRO.
4. **IFEval as the sensitive task.** It has the largest mean loss on v2 and one catastrophic cell. Test whether failures are format violations caused by small token-level changes over long outputs, by measuring the flip rate and KL divergence against FP16 alongside accuracy.
5. **Noise floor for this benchmark suite.** Rerun three FP16 and three W4 configurations with bootstrap intervals and paired tests on per-item outputs. Deliverable: the smallest average delta on each leaderboard that is distinguishable from zero. Most of the paper's method ranking can then be re-read against it.
6. **Does 8-bit GPTQ really lose to 4-bit at 70B?** Rerun Llama-3.1-70B W8A16 with 512 calibration samples and with a second seed. If GPQA returns to about 16, the RQ3 reversal disappears.
7. **Judge noise on MT-Bench.** Re-judge the 36 answer sets several times and with a second judge model, and regress score on answer length. This tests the authors' concision hypothesis, which they state without length data, and gives error bars for Table 6.
8. **Second-turn degradation.** GPTQ loses more in turn 2, AWQ does not. Test with longer dialogues whether the loss grows with context length, which would point to weight-quantization error compounding over the generated context.
9. **Rescuing 1B models at 4 bits.** Llama-3.2-1B keeps 24% (AutoRound) or 54% (AWQ) of its GSM8k score. Measure how much is recovered by smaller groups, by 8-bit protection of a few layers, or by chat-formatted calibration data.
10. **Chat-formatted calibration.** Calibrate the same W4 method on raw text and on templated dialogue. Prediction: IFEval and TruthfulQA losses shrink, MMLU is unchanged.
11. **Static FP8 at scale.** At 405B, FP8 here loses 3.74 on IFEval and 1.28 on the v2 average; Kurtic et al.'s dynamic recipe shows no loss on the v2 average (48.7 against 48.7, per `BF16Tradeoffs.md`). Compare static per-tensor and dynamic per-token FP8 on one model.
12. **Perplexity against task loss.** Compute perplexity for these same checkpoints and correlate with the 12 task deltas. This tests the claim the paper makes and does not check, and adds a data point to compare with Jin et al.'s finding that perplexity tracks benchmark performance (`StrategyEvaluation.md`).
13. **Equal-memory frontier below 4 bits.** The 4-bit 3B model at 1.5 GB beats the FP16 1B model at 2 GB by about 12 points on v1. Add 3-bit and 2-bit methods from this project to find where the larger model stops winning.

## Reproducibility

- **Package versions (p.15)**: Accelerate 1.2.1, Transformers 4.47.1, vLLM 0.6.6.post1, llmcompressor 0.3.1, auto-gptq 0.7.1, autoawq 0.2.7.post3, bitsandbytes 0.45.0, lm_eval 0.4.4, fschat 0.2.36. AutoRound is not listed.
- **Seeds (p.15)**: lm-eval defaults: Python 0, NumPy 1234, Torch 1234, few-shot 1234. No calibration or quantization seed. One run per configuration.
- **Decoding (p.15)**: greedy in lm-eval; vLLM temperature, top-k and top-p set for greedy. [FROM MEMORY] FastChat's MT-Bench answer generation uses category-specific temperatures by default; the paper does not say whether those were overridden.
- **Quantization hyperparameters**: the listings in Figs 3-7 (pp.17-18), reproduced under "Experimental setup". Group size 128 for GPTQ and AWQ (p.16). Damping 0.1 (AutoGPTQ) and 0.01 (llmcompressor). SmoothQuant strength 0.8, or 0.7 for Llama-3.2.
- **Calibration**: Table 9 (p.21), with the 405B SmoothQuant row missing.
- **Evaluation settings**: few-shot counts and metrics on pp.15-16; normalization formula on p.16, with a Colab link.
- **Code and artifacts**: none released. No per-item outputs, so no paired statistics can be recomputed.
- **Runtime and cost**: more than 30 days is given as the reason 405B was not fully covered (p.5). MT-Bench judging cost about 200 US dollars (p.13). No quantization time, no evaluation time per model, no GPU allocation per run.
- **Not stated, and needed to reproduce**: Hugging Face repository IDs; whether quantized checkpoints were produced or downloaded; AutoRound version and configuration; the backend used per row; batch size and generation length limits; whether lm-eval applied chat templates and how few-shot examples were formatted; the GPT-4 model version and judge prompt version; how the 405B model was partitioned across the four servers.
