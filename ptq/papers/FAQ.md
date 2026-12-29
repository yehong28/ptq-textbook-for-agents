# FAQ: Mitigating Quantization Error via Regenerating Calibration Data with Family-Aware Quantization

- **Title (p.1)**: FAQ: Mitigating Quantization Error via Regenerating Calibration Data with Family-Aware Quantization. Title check passed: it matches the paper this note was commissioned for.
- **PDF**: `ptq/inbox/pdf/FAQ.pdf` (read through the page-marked text and the three-page chunks under `ptq/inbox/text/2601.11200/`)
- **Authors (p.1)**: Haiyang Xiao*, Weiqing Li*, Jinyue Guo, Guochao Jiang, Guohua Liu, Yuewei Zhang† (* equal contributions, † corresponding author)
- **Affiliations (p.1)**: Alibaba Cloud Computing (all six); Chinese Academy of Sciences (second affiliation of Jinyue Guo)
- **Venue / status**: none printed; arXiv preprint. The two-column layout with an unnumbered Limitations section after the conclusion (p.9) is ACL style [FROM MEMORY], but that is my observation, not a printed venue.
- **arXiv stamp (p.1 margin)**: arXiv:2601.11200v1 [cs.LG], 16 Jan 2026
- **Code**: none. No code, regenerated calibration set or prompt is linked anywhere in the 17 pages. The only URLs are footnotes to third-party tools (lm-evaluation-harness, evalscope, sglang, vllm; p.13) and the AIME reference (p.9).

## Read coverage

- 17 pages, all read in full: main text pp.1-8, Limitations p.9, references pp.9-11 (read as a list), Appendix A.1-A.4 pp.11-15, Figures 4-5 p.16, Listings 1-5 pp.16-17.
- Read both ways: the page-marked text (`ptq/inbox/text/FAQ.txt`) and every rendered three-page PDF chunk (p001-003 through p016-017). Equations 1-5 were read from the rendered page. Tables 1-11 were transcribed from the text layer, compared with the rendered pages, and cross-checked by recomputing every Avg column and AVG row from the cells.
- Figures: Fig. 1 (p.1) and Fig. 2 (p.4) are schematics; I read their printed text and the four numbers printed inside Fig. 2. Fig. 3 (p.5) is a scatter plot; the first pass did not read coordinates off it, on the assumption that the same quantities are in Tables 2-3. Figs. 4-5 (p.16) are 3-D surface plots; I also viewed the embedded panel images at full resolution to read the printed axis labels and tick ranges. [verifier] Fig. 3 is an embedded 889 x 690 raster, so the verification pass read its twelve marker centres by pixel position against the gridlines (about 0.01 per pixel on either axis). Ten agree with Tables 2-3; the two SPQR markers do not (see Figures under Results). The two activation thumbnails inside Fig. 2 were also extracted and compared with the Fig. 4-5 panels.
- Not recoverable: any numeric summary of the activation plots (the paper prints no statistic for them, and I do not estimate surface heights). [verifier] The plotted positions in Fig. 3, listed here in the first pass, are recoverable and are now read.
- [FROM MEMORY] marks anything not in the PDF. "(mine)" marks my own arithmetic or inference. Paper statements are paraphrased, not quoted, unless in quotation marks. [verifier] marks a passage added or changed by the independent verification pass; the full list is in the Verification log at the end.

## Core problem

What the paper says fails: PTQ methods calibrate on a small set of human-written samples. The paper argues that such a set does not reproduce the activation distribution the model sees at inference, which biases the quantization parameters (abstract and Fig. 1 caption, p.1). Section 3.1 (p.3) adds a second complaint: the full-precision activations that standard calibration data elicit are hostile to quantization because they contain sparse, high-magnitude outliers, and algorithm-side fixes such as GPTQ or GPTAQ's asymmetric calibration only compensate after the fact.

The claimed fix leaves the PTQ algorithm alone and replaces the data. Each seed calibration query is sent to a larger model of the same family (the Elder Sibling), which writes a new answer with chain-of-thought reasoning. Three candidates are generated, an external LLM judge picks one, and the result is wrapped in the target model's chat template (Sec. 4.1-4.2, p.4). The paper claims this data produces smoother activations in the target model (Fig. 2, p.4; Figs. 4-5, p.16) and cuts quantization-induced accuracy loss by up to 28.5% (abstract, p.1).

[verifier] Two further claims from the contribution list (p.2): a novelty claim, that to the authors' knowledge this is the first work to use family priors for PTQ calibration data, and a claim that family priors can matter more for quantization than broader architectural similarity. Sec. 2.2 (pp.2-3) also states the aim of closing the gap to QAT through data alone; no QAT number appears anywhere in the paper.

Size of the effect as printed, Qwen3-8B, mean over six method/bit configurations: GRMC 63.7 to 63.9 against BF16 64.7 (Table 2, p.6); SDC 67.0 to 68.0 against BF16 73.2 (Table 3, p.7); WikiText-2 perplexity 13.29 to 13.01, C4 41.05 to 39.21, LAMBADA 6.86 to 6.91 against BF16 12.20 / 36.37 / 6.19 (Table 1, p.5). GRMC is the mean of 12 general tasks and SDC the mean of AIME, MATH-500 and LiveCodeBench (Fig. 2 caption, p.4).

## Mathematics

The paper has five equations, no theorem, no lemma and no derivation. Notation (p.3): $W$ weight matrix, $\mathbf{A}$ input activations, $Q(\cdot)$ a quantization operator, $\mathcal{Q}$ the set of feasible quantized weights.

**Symmetric layer objective (Eq. 1, p.3)**, attributed to GPTQ:

$$O(W, \mathbf{A}) = \min_{Q(\cdot)\in\mathcal{Q}} \|Q(W)\mathbf{A} - W\mathbf{A}\|_F^2 \tag{1}$$

The paper's point: in practice $\mathbf{A}$ is produced by the already-quantized preceding layers, not the full-precision activation $\tilde{\mathbf{A}}$, and the mismatch grows with depth (p.3).

**Asymmetric layer objective (Eq. 2, p.3)**:

$$O(W, \mathbf{A}, \tilde{\mathbf{A}}) = \min_{Q(\cdot)\in\mathcal{Q}} \|Q(W)\mathbf{A} - W\tilde{\mathbf{A}}\|_F^2 \tag{2}$$

The sentence introducing Eq. 2 cites Frantar et al. (2023), i.e. GPTQ, for the asymmetric framework, while the preceding paragraph credits GPTAQ (Li et al., 2025) as the inspiration (p.3). In this project's GPTAQ note (`GPTQv2.md`, its Eq. 4-5) the asymmetric objective is GPTAQ's contribution and GPTQ is the symmetric one, so the citation on Eq. 2 looks wrong (mine). [verifier] The reference list prints the Frantar et al. entry under the title "OPTQ" (p.9); [FROM MEMORY] that is the title the GPTQ paper carries in the ICLR 2023 proceedings, so it is the same paper and the point stands.

**FAQ objectives (Eq. 3-5, p.3).** FAQ builds a calibration set $\mathcal{D}_{\text{FAQ}}$ that elicits new full-precision activations $\widehat{\mathbf{A}}$. As printed, with layer index $n$:

$$O(W_n, \mathbf{A}_n, \widehat{\mathbf{A}}) = \min_{Q(\cdot)\in\mathcal{Q}} \|Q(W_n)\mathbf{A}_n - W_n\mathbf{A}_n\|_F^2 \tag{3}$$

$$O(W_n, \mathbf{A}_n, \widehat{\mathbf{A}}_n) = \min_{Q(\cdot)\in\mathcal{Q}} \big\|Q(W_n)\mathbf{A}_n - W_n\widehat{\mathbf{A}}_n\big\|_F^2 \tag{4}$$

$$\mathbf{A}_{n+1} = Q(W_n)\mathbf{A}_n,\qquad \widehat{\mathbf{A}}_{n+1} = W_n\widehat{\mathbf{A}}_n,\qquad \mathbf{A}_0 = \widehat{\mathbf{A}}_0 \tag{5}$$

Eq. 3 is Eq. 1 with a layer subscript; its left side lists $\widehat{\mathbf{A}}$ but the right side does not depend on it. Eq. 4 is Eq. 2 with $\tilde{\mathbf{A}}$ replaced by $\widehat{\mathbf{A}}_n$. Eq. 5 defines the two streams: a quantized stream $\mathbf{A}_n$ and a full-precision stream $\widehat{\mathbf{A}}_n$, started from the same input.

The claim attached to them is verbal (p.3): activations under FAQ data are smoother and more concentrated than under the original data, so the objective becomes easier to optimize, and a plain symmetric quantizer on FAQ data is then enough because much less asymmetric error correction is needed. The text points to Eq. 3-5 as describing this. No step connects smoothness to either objective.

**Assumptions built into Eq. 1-5** (stated or implied, p.3):
1. A linear chain. Eq. 5 passes $Q(W_n)\mathbf{A}_n$ straight to the next layer: no nonlinearity, normalization, attention or residual path.
2. Both streams share the input, $\mathbf{A}_0 = \widehat{\mathbf{A}}_0$.
3. Smoother calibration activations imply lower quantization error at inference. This is asserted, not derived or measured.

**Filling the gap between Eq. 3 and Eq. 4 (my derivation, not in the paper).** Let $\Delta W_n = Q(W_n) - W_n$ and $E_n = \mathbf{A}_n - \widehat{\mathbf{A}}_n$. Then

$$Q(W_n)\mathbf{A}_n - W_n\widehat{\mathbf{A}}_n = \Delta W_n\mathbf{A}_n + W_nE_n ,$$

$$\big\|Q(W_n)\mathbf{A}_n - W_n\widehat{\mathbf{A}}_n\big\|_F^2 = \underbrace{\|\Delta W_n\mathbf{A}_n\|_F^2}_{\text{Eq. 3}} + \|W_nE_n\|_F^2 + 2\,\langle \Delta W_n\mathbf{A}_n,\; W_nE_n\rangle_F .$$

By Eq. 5, $E_{n+1} = Q(W_n)\mathbf{A}_n - W_n\widehat{\mathbf{A}}_n = \Delta W_n\mathbf{A}_n + W_nE_n$ with $E_0 = 0$, so the residual inside Eq. 4 at layer $n$ is exactly the drift $E_{n+1}$. Unrolling,

$$E_n = \sum_{k=0}^{n-1} W_{n-1}W_{n-2}\cdots W_{k+1}\,\Delta W_k\mathbf{A}_k, \qquad \|E_n\|_F \le \sum_{k=0}^{n-1}\Big(\prod_{j=k+1}^{n-1}\|W_j\|_2\Big)\,\|\Delta W_k\mathbf{A}_k\|_F .$$

So under the paper's own linear model the gap between the symmetric and asymmetric objectives is governed by the earlier layers' symmetric errors $\|\Delta W_k\mathbf{A}_k\|_F$. If the data make every symmetric error small, the two objectives nearly coincide and asymmetric correction buys little. That is the only precise reading I can give to the paper's appeal to Eq. 3-5.

**Where the calibration data actually enter (my derivation).** $\|\Delta W\mathbf{A}\|_F^2 = \mathrm{tr}(\Delta W\,H\,\Delta W^\top)$ with $H = \mathbf{A}\mathbf{A}^\top = \sum_t a_ta_t^\top$. A token whose channel $j$ has magnitude $M$ adds $M^2$ to $H_{jj}$, so data with fewer and lower spikes give a smaller $H$ and a smaller calibration loss for the same $\Delta W$. That is a statement about the loss measured on the calibration set. The deployed error is $\mathrm{tr}(\Delta W\,H_{\text{inf}}\,\Delta W^\top)$ with $H_{\text{inf}}$ from inference-time inputs, and changing the calibration set changes $H_{\text{cal}}$, not $H_{\text{inf}}$. For a compensation-based quantizer the quantity that matters is $\mathrm{tr}\big(\Delta W^\star(H_{\text{cal}})\,H_{\text{inf}}\,\Delta W^\star(H_{\text{cal}})^\top\big)$, which is smallest when $H_{\text{cal}}$ matches $H_{\text{inf}}$, not when $H_{\text{cal}}$ is small or smooth. The paper states the matching criterion itself (calibration data should emulate the activations seen at inference, p.3), but its evidence (Figs. 4-5) is about smoothness, and it never compares either calibration set with an inference-time reference.

A related point: the method is motivated by more accurate quantization parameters, with scales and zero-points given as the examples (p.3, p.4). In the four quantizers tested, as described in this project's notes, calibration data enter through $H$ (GPTQ, SpQR), through $H$ and $\Delta X X^\top$ (GPTAQ) or through per-channel mean $|x|$ and a layer-output loss (AWQ); none of them calibrates an activation scale or zero-point (`GPTQ.md`, `SpQR.md`, `GPTQv2.md`, `AWQ.md`). The scale/zero-point framing applies literally only if activations are quantized, which the paper states only for Table 11 (label w8a8-int8, p.15).

## Algorithm

No algorithm box. Reconstructed from Sec. 4.1-4.2 (p.4) and App. A.1.1 (p.11):

```
input: target model M (e.g. Qwen3-8B)
       seed calibration queries S              # source dataset never named
       elder sibling G, same family, larger    # Qwen3-235B-A22B (Fig. 2 caption p.4, p.7)
       external judge J                        # Qwen2.5-72B-Instruct given as an example (p.4)
       PTQ method P in {GPTQ, AWQ, SpQR, GPTAQ}, group_size 128, 256 calibration samples (p.11)

for q in S:                                    # step 1: In-family Synthesis with CoT (p.4)
    for k in 1..3:
        r_k <- G(q), prompted to give the final answer plus intermediate reasoning
    r*  <- candidate with the highest score from J      # step 2: Quality-driven Selection (p.4)
    x_q <- chat_template_M(q, r*)                       # step 3: Template-based Data Assembly (p.4)
D_FAQ <- {x_q}
M_quant <- P(M, calibration = D_FAQ)           # P itself unchanged (plug-and-play, p.5)
```

Variants in the paper: generator = DeepSeek-R1 for the +ds arm (p.7); generator = Llama3-405B for Llama3.1-8B-Instruct (p.13); generator = the target model itself (self-generation) for DeepSeek-R1 and for the +FAQ-8B arm (pp.13, 15).

Not specified anywhere: the generation prompt, the CoT instruction text, temperature or length limits for the generator, the judge's scoring rubric, whether the judge sees the reasoning, and what happens when all three candidates are poor (the paper says only that selection filters out nonsensical generations, p.4).

**Cost.** None reported: no generator or judge tokens, no wall-clock, no GPU-hours, no calibration token count, no memory. From the stated numbers, 256 samples at three candidates each means at least 768 calls to a 235B-class generator plus 256 judge calls, if one seed query yields one sample (mine; the paper does not give the number of seed queries). PTQ cost is unchanged per calibration token, but regenerated CoT answers are presumably longer than the seed answers, and sample length is not reported.

## Experimental setup

- **Target models**: Qwen3-8B (dense); DeepSeek-R1-0528-Qwen3-8B (Qwen3-8B distilled from DeepSeek-R1-0528); Qwen3-30B-A3B (MoE) (p.5, p.11). Appendix only: Llama3.1-8B-Instruct and DeepSeek-R1 (p.13).
- **Generators**: Qwen3-235B-A22B for Qwen3-8B (Fig. 2 caption, p.4) and for the +qw arm on the distilled model (p.7) [verifier: the first pass wrote "for Qwen targets"; the generator for Qwen3-30B-A3B is never named (Sec. 5.3.2, p.8; A.2.2, p.12), presumably the same model]; DeepSeek-R1 for the +ds arm (p.7); Llama3-405B for Llama3.1-8B-Instruct; self-generation for DeepSeek-R1, because no much larger public model exists for it (p.13). Judge: Qwen2.5-72B-Instruct, given as an example (p.4); the judge for the Llama and DeepSeek runs is not stated.
- **PTQ methods and bit widths**: GPTQ and GPTAQ at INT4 and INT8; AWQ and SPQR at INT4 only, described as their standard configuration; Qwen3-30B-A3B only with GPTQ and SPQR, for unspecified library or architecture reasons (p.11).
- **Which tensors are quantized**: not stated for the main tables. Rows are labelled only INT4 / INT8 / BF16. The introduction describes PTQ as converting both weights and activations to integers (p.1); the four methods are weight quantizers in their own papers (project notes cited above). Only Table 11 carries an explicit w8a8-int8 label (p.15). KV-cache quantization is never mentioned.
- **Granularity**: group_size 128 for all procedures (p.11). Symmetric vs asymmetric, clipping, damping, activation ordering, AWQ grid and SpQR outlier settings are not stated.
- **Calibration data**: 256 samples (p.11). The seed dataset is never named. Sequence length, truncation and whether the baseline samples are chat-templated are not stated. Fig. 1 (p.1) shows a question with an answer as the baseline sample, and Sec. 4.1 (p.4) describes the seed set as a set of queries, so the seed set appears to be question-answer style. [verifier] The paper characterizes the baseline set only in general terms: human-provided (Fig. 1 caption, p.1), generic, standard and pre-existing (Sec. 4, p.3), real-world (Sec. 4.1, p.4).
- **Baselines**: the same PTQ method with the original calibration data (abstract, p.1). All baseline numbers appear to be the authors' own runs; no table entry is attributed to another paper.
- **Software (p.13)**: torch 2.7.0, transformers 4.53.0, gptqmodel 4.0.0, sglang 0.4.9, vllm 0.9.1, lm_eval 0.4.9, evalscope 2.0.0. Which implementation ran each of AWQ, GPTAQ and SPQR is not stated; gptqmodel is the only quantization library listed.
- **Evaluation (p.5, pp.11-13)**: perplexity on WikiText-2, C4, LAMBADA; 12 general tasks (ARC-c, ARC-e, BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA, SIQA, WinoGrande, IFEval, MGSM, INCLUDE), all zero-shot; AIME'24, AIME'25, MATH-500, LiveCodeBench v5 and v6 with pass@1. IFEval is strict prompt-level accuracy, MGSM flexible-extract exact match, INCLUDE the Chinese subset only (p.11). lm_eval for perplexity and general tasks, evalscope for the specialized ones (p.13). The perplexity variant (token, word or byte) is not stated. [verifier] The first pass also listed the evaluation context length as not stated. Listing 1 passes `max_length=16384` to lm_eval for the perplexity tasks, named there as `wikitext` and `c4` (p.16; no LAMBADA command is shown), and Listing 2 passes `max_length=32768` for IFEval (p.17). How `max_length` maps to the perplexity window is not explained.
- **lm_eval modes [verifier] (A.3.1, p.13)**: IFEval and MGSM run in `generate_until` mode, every other lm_eval task in `loglikelihood_rolling` mode. IFEval can only be served through vLLM. The listings show a chat template only for IFEval (Listing 2) and for the evalscope tasks (Listing 3); perplexity goes through the plain completions endpoint (`local-completions`, Listing 1).
- **Sampling at evaluation (Listings 1-3, pp.16-17)**: temperature 0.6, top_k 20, top_p 0.95, max_gen_toks / max_tokens 32768; evalscope with `"n":8`, `enable_thinking: true`, chat template `qwen3`.
- **Repeats (pp.12-13)**: each model-method configuration is evaluated 4 to 8 times for perplexity and general accuracy and 32 to 64 times for AIME; only means are reported.
- **Hardware**: NVIDIA H20 GPUs (p.13); count not stated. The serving commands use `--tensor-parallel-size 4` (Listings 4-5, p.17).

## Results

+FAQ rows use regenerated calibration data; the row above each uses the original data. In the paper bold marks the better of each pair.

**Table 1 (p.5), Qwen3-8B perplexity (lower is better):**

| Bits | Method | Wiki2 | C4 | Lambada |
|---|---|---|---|---|
| BF16 | - | 12.20 | 36.37 | 6.19 |
| INT8 | GPTQ | 12.20 | 36.36 | 6.25 |
| INT8 | +FAQ | 12.19 | 36.33 | 6.23 |
| INT8 | GPTAQ | 12.22 | 36.37 | 6.21 |
| INT8 | +FAQ | 12.22 | 36.40 | 6.16 |
| INT4 | GPTQ | 13.10 | 38.97 | 7.55 |
| INT4 | +FAQ | 12.95 | 38.62 | 7.26 |
| INT4 | AWQ | 12.80 | 38.72 | 6.90 |
| INT4 | +FAQ | 12.73 | 38.60 | 7.16 |
| INT4 | SPQR | 16.40 | 56.70 | 7.37 |
| INT4 | +FAQ | 14.95 | 46.27 | 8.03 |
| INT4 | GPTAQ | 13.01 | 39.17 | 6.88 |
| INT4 | +FAQ | 12.99 | 39.01 | 6.62 |
| AVG | Quant | 13.29 | 41.05 | 6.86 |
| AVG | +FAQ | 13.01 | 39.21 | 6.91 |

**Table 2 (p.6), Qwen3-8B, 12 general tasks (accuracy, higher is better):**

| Bits | Method | ARC_c | ARC_e | BoolQ | HellaS. | Lam. | OBQA | PIQA | SIQA | WinoG. | IFEval | MGSM | IncL. | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | - | 55.2 | 83.6 | 86.7 | 57.1 | 61.6 | 31.4 | 76.6 | 41.8 | 68.0 | 84.8 | 54.6 | 75.4 | 64.7 |
| INT8 | GPTQ | 55.1 | 83.5 | 86.6 | 57.2 | 61.4 | 31.4 | 76.8 | 41.5 | 67.7 | 83.0 | 54.0 | 75.4 | 64.5 |
| INT8 | +FAQ | 55.0 | 83.4 | 86.6 | 57.1 | 61.5 | 31.1 | 76.9 | 41.6 | 68.1 | 83.2 | 54.9 | 75.8 | 64.6 |
| INT8 | GPTAQ | 55.0 | 83.6 | 86.5 | 57.1 | 61.4 | 31.6 | 76.6 | 41.4 | 68.3 | 83.3 | 54.5 | 75.8 | 64.6 |
| INT8 | +FAQ | 55.5 | 83.7 | 86.4 | 57.1 | 61.7 | 31.5 | 76.7 | 41.6 | 68.0 | 83.8 | 54.7 | 75.6 | 64.7 |
| INT4 | GPTQ | 52.7 | 80.9 | 86.3 | 55.9 | 59.0 | 29.8 | 76.3 | 41.1 | 68.5 | 81.3 | 56.4 | 71.2 | 63.3 |
| INT4 | +FAQ | 51.8 | 81.6 | 85.8 | 55.9 | 59.6 | 31.2 | 76.8 | 42.1 | 68.2 | 82.1 | 53.7 | 69.7 | 63.2 |
| INT4 | AWQ | 52.8 | 81.4 | 86.7 | 56.0 | 60.1 | 30.2 | 76.2 | 41.0 | 67.5 | 82.1 | 54.2 | 73.9 | 63.5 |
| INT4 | +FAQ | 53.1 | 81.6 | 86.4 | 56.0 | 60.6 | 30.8 | 76.1 | 40.5 | 67.0 | 83.6 | 56.6 | 71.8 | 63.7 |
| INT4 | SPQR | 54.5 | 83.0 | 85.9 | 56.4 | 59.3 | 29.8 | 76.0 | 40.8 | 66.8 | 82.8 | 53.3 | 70.3 | 63.2 |
| INT4 | +FAQ | 53.5 | 80.9 | 86.1 | 56.0 | 59.8 | 30.4 | 77.3 | 40.5 | 68.4 | 83.6 | 51.8 | 71.1 | 63.3 |
| INT4 | GPTAQ | 53.0 | 81.5 | 85.3 | 55.3 | 60.1 | 31.6 | 75.7 | 41.0 | 66.9 | 82.3 | 51.4 | 71.9 | 63.0 |
| INT4 | +FAQ | 53.8 | 82.0 | 86.4 | 55.8 | 60.0 | 29.6 | 75.9 | 41.0 | 68.6 | 83.1 | 53.8 | 74.0 | 63.7 |
| AVG | Quant | 53.9 | 82.3 | 86.2 | 56.3 | 60.2 | 30.7 | 76.2 | 41.1 | 67.6 | 82.5 | 54.0 | 73.1 | 63.7 |
| AVG | +FAQ | 53.8 | 82.2 | 86.3 | 56.3 | 60.5 | 30.8 | 76.6 | 41.2 | 68.1 | 83.2 | 54.2 | 73.0 | 63.9 |

**Table 3 (p.7), Qwen3-8B, math and code (pass@1, higher is better):**

| Bits | Method | AIME 24 | AIME 25 | Math 500 | L.C.B. v5 | L.C.B. v6 | Avg |
|---|---|---|---|---|---|---|---|
| BF16 | - | 83.3 | 76.7 | 95.2 | 58.1 | 52.6 | 73.2 |
| INT8 | GPTQ | 76.3 | 68.3 | 94.6 | 57.2 | 48.9 | 69.1 |
| INT8 | +FAQ | 79.2 | 62.9 | 95.1 | 58.7 | 50.0 | 69.2 |
| INT8 | GPTAQ | 74.6 | 68.8 | 94.7 | 53.3 | 48.7 | 68.0 |
| INT8 | +FAQ | 78.3 | 69.2 | 94.2 | 56.3 | 50.0 | 69.6 |
| INT4 | GPTQ | 74.2 | 59.2 | 95.0 | 52.1 | 46.3 | 65.3 |
| INT4 | +FAQ | 73.3 | 66.7 | 95.1 | 51.5 | 47.2 | 66.8 |
| INT4 | AWQ | 72.5 | 63.3 | 94.9 | 53.9 | 48.6 | 66.6 |
| INT4 | +FAQ | 75.4 | 65.0 | 94.9 | 55.1 | 48.9 | 67.9 |
| INT4 | SPQR | 74.6 | 65.6 | 94.2 | 50.6 | 45.4 | 66.1 |
| INT4 | +FAQ | 76.7 | 65.6 | 94.4 | 54.2 | 46.4 | 67.5 |
| INT4 | GPTAQ | 78.3 | 62.5 | 94.8 | 52.7 | 46.4 | 67.0 |
| INT4 | +FAQ | 75.0 | 64.4 | 94.8 | 53.3 | 48.2 | 67.2 |
| AVG | Quant | 75.1 | 64.6 | 94.7 | 53.3 | 47.4 | 67.0 |
| AVG | +FAQ | 76.3 | 65.6 | 94.8 | 54.8 | 48.4 | 68.0 |

**Per-configuration change with FAQ on Qwen3-8B (mine, from Tables 1-3; a negative perplexity change is an improvement):**

| Config | Wiki2 | C4 | Lambada ppl | GRMC | SDC |
|---|---|---|---|---|---|
| GPTQ INT8 | -0.01 | -0.03 | -0.02 | +0.1 | +0.1 |
| GPTAQ INT8 | 0.00 | +0.03 | -0.05 | +0.1 | +1.6 |
| GPTQ INT4 | -0.15 | -0.35 | -0.29 | -0.1 | +1.5 |
| AWQ INT4 | -0.07 | -0.12 | +0.26 | +0.2 | +1.3 |
| SPQR INT4 | -1.45 | -10.43 | +0.66 | +0.1 | +1.4 |
| GPTAQ INT4 | -0.02 | -0.16 | -0.26 | +0.7 | +0.2 |

Cell tallies (mine): Table 1, FAQ better in 14 of 18 cells, tied in 1, worse in 3. Table 2, better in 42 of 72 task cells, tied in 5, worse in 25; the Avg column is higher in 5 of 6 configurations, by 0.1 in three of them. IFEval is the only general task that improves in all six pairs. Table 3, better in 22 of 30 cells, tied in 3, worse in 5; the Avg column is higher in all six.

**Table 4 (p.8), DeepSeek-R1-0528-Qwen3-8B, calibration data regenerated by DeepSeek-R1 (+ds) vs Qwen3-235B-A22B (+qw):**

| Bits | Method | Wiki2 | C4 | Lam. | GRMC | SDC |
|---|---|---|---|---|---|---|
| BF16 | - | 13.23 | 40.83 | 27.32 | 60.64 | 71.57 |
| INT8 | GPTQ+ds | 13.24 | 40.85 | 27.42 | 60.74 | 70.44 |
| INT8 | GPTQ+qw | 13.24 | 40.86 | 27.41 | 60.77 | 70.89 |
| INT8 | GPTAQ+ds | 13.20 | 40.73 | 27.32 | 60.42 | 69.80 |
| INT8 | GPTAQ+qw | 13.21 | 40.72 | 27.12 | 60.51 | 69.93 |
| INT4 | GPTQ+ds | 14.30 | 44.27 | 33.95 | 58.26 | 67.14 |
| INT4 | GPTQ+qw | 14.22 | 44.24 | 31.90 | 58.27 | 68.26 |
| INT4 | AWQ+ds | 13.93 | 43.29 | 33.65 | 59.19 | 66.83 |
| INT4 | AWQ+qw | 13.87 | 43.00 | 30.11 | 59.27 | 68.20 |
| INT4 | SPQR+ds | 14.36 | 44.18 | 34.61 | 58.00 | 65.16 |
| INT4 | SPQR+qw | 14.35 | 44.58 | 29.77 | 58.28 | 67.11 |
| INT4 | GPTAQ+ds | 14.37 | 44.12 | 33.66 | 58.98 | 67.69 |
| INT4 | GPTAQ+qw | 14.31 | 44.18 | 29.89 | 59.65 | 68.03 |
| AVG | Quant+ds | 13.90 | 42.91 | 31.77 | 59.27 | 67.84 |
| AVG | Quant+qw | 13.87 | 42.93 | 29.37 | 59.46 | 68.74 |

There is no row for the original (seed) calibration data on this model.

**Table 5 (p.8), Qwen3-30B-A3B (MoE):**

| Bits | Method | Wiki2 | C4 | Lam. | GRMC | SDC |
|---|---|---|---|---|---|---|
| BF16 | - | 10.89 | 30.13 | 5.44 | 66.85 | 74.37 |
| INT8 | GPTQ | 11.02 | 30.84 | 5.58 | 66.55 | 71.50 |
| INT8 | +FAQ | 11.02 | 30.84 | 5.56 | 66.81 | 72.29 |
| INT4 | GPTQ | 11.36 | 31.87 | 6.21 | 65.37 | 71.53 |
| INT4 | +FAQ | 11.32 | 31.60 | 6.14 | 65.53 | 71.78 |
| INT4 | SPQR | 13.08 | 40.49 | 6.55 | 65.10 | 70.69 |
| INT4 | +FAQ | 11.83 | 34.81 | 6.01 | 65.36 | 71.66 |
| AVG | Quant | 11.82 | 34.40 | 6.11 | 65.67 | 71.24 |
| AVG | +FAQ | 11.39 | 32.42 | 5.90 | 65.90 | 71.91 |

### Appendix results

**Table 6 (p.12), DeepSeek-R1-0528-Qwen3-8B, general tasks per benchmark:**

| Bits | Method | ARC_c | ARC_e | BoolQ | HellaS. | Lam. | OBQA | PIQA | SIQA | WinoG. | IFEval | MGSM | IncL. | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | - | 52.05 | 80.3 | 86.39 | 58.41 | 36.89 | 31 | 76.06 | 43.09 | 62.12 | 73.01 | 58.1 | 70.28 | 60.64 |
| INT8 | GPTQ+ds | 52.31 | 79.97 | 86.38 | 58.32 | 36.72 | 31.1 | 76.25 | 43.09 | 62.35 | 74.45 | 58.25 | 69.73 | 60.74 |
| INT8 | GPTQ+qw | 52.14 | 80.16 | 86.33 | 58.38 | 36.74 | 30.9 | 76.47 | 42.84 | 62 | 75.48 | 58.05 | 69.82 | 60.78 |
| INT8 | GPTAQ+ds | 52.3 | 80.09 | 86.35 | 58.34 | 36.67 | 31.2 | 76.2 | 42.79 | 61.64 | 75.33 | 53.93 | 70.19 | 60.42 |
| INT8 | GPTAQ+qw | 52.48 | 80.12 | 86.33 | 58.24 | 36.75 | 30.6 | 76.34 | 42.48 | 62.28 | 75.79 | 54.57 | 70.18 | 60.51 |
| INT4 | GPTQ+ds | 50.64 | 78.18 | 84.46 | 56.68 | 35.36 | 30 | 74.65 | 41.05 | 61.17 | 70.15 | 51.72 | 65.05 | 58.26 |
| INT4 | GPTQ+qw | 51.07 | 77.76 | 84.09 | 56.24 | 36.7 | 29.8 | 74.95 | 41.74 | 59.87 | 70.89 | 51.37 | 64.77 | 58.27 |
| INT4 | AWQ+ds | 50.56 | 78.22 | 84.99 | 57.05 | 35.45 | 31.7 | 76.34 | 42.35 | 60.74 | 72.83 | 51.92 | 68.17 | 59.19 |
| INT4 | AWQ+qw | 50.18 | 78.43 | 85.14 | 56.94 | 36.68 | 30.6 | 75.85 | 42.02 | 61.84 | 73.39 | 51.25 | 68.9 | 59.27 |
| INT4 | SPQR+ds | 51.84 | 78.26 | 84.65 | 56.28 | 34.36 | 30.2 | 76.06 | 40.2 | 60.66 | 69.87 | 49.78 | 63.85 | 58.00 |
| INT4 | SPQR+qw | 50.68 | 76.96 | 83.41 | 56.93 | 36.69 | 29.4 | 76.12 | 41.33 | 60.69 | 73.57 | 48.95 | 64.59 | 58.28 |
| INT4 | GPTAQ+ds | 51.45 | 79.13 | 85.38 | 56.28 | 35.42 | 30.7 | 75.22 | 41.3 | 61.41 | 71.86 | 53.52 | 66.06 | 58.98 |
| INT4 | GPTAQ+qw | 52.09 | 79.15 | 85.23 | 56.12 | 37.35 | 30.6 | 76.55 | 42.15 | 62.47 | 73.78 | 53.1 | 67.25 | 59.65 |
| AVERAGE | Quant+ds | 51.52 | 78.98 | 85.37 | 57.16 | 35.66 | 30.82 | 75.79 | 41.80 | 61.33 | 72.42 | 53.19 | 67.18 | 59.27 |
| AVERAGE | Quant+qw | 51.44 | 78.76 | 85.09 | 57.14 | 36.82 | 30.32 | 76.05 | 42.09 | 61.53 | 73.82 | 52.88 | 67.59 | 59.46 |

**Table 7 (p.13), DeepSeek-R1-0528-Qwen3-8B, specialized tasks per benchmark.** Row labels are reproduced as printed (GPTQ / +FAQ and so on). The Avg values match Table 4's +ds / +qw columns, and App. A.2.1 (p.12) says Tables 6 and 7 compare +qw with +ds, so the unlabelled rows here are the +ds arm, not a seed-data baseline.

| Bits | Method | AIME'24 | AIME'25 | Math-500 | LiveCodeBench_v5 | LiveCodeBench_v6 | Avg |
|---|---|---|---|---|---|---|---|
| BF16 | - | 86.67 | 65.63 | 93.6 | 61.08 | 50.86 | 71.57 |
| INT8 | GPTQ | 82.92 | 66.15 | 93.2 | 60.78 | 49.14 | 70.44 |
| INT8 | +FAQ | 84.17 | 68.65 | 93.5 | 58.68 | 49.43 | 70.89 |
| INT8 | GPTAQ | 82.78 | 65.94 | 92.93 | 58.08 | 49.29 | 69.80 |
| INT8 | +FAQ | 83.06 | 67.09 | 92.67 | 58.28 | 48.57 | 69.93 |
| INT4 | GPTQ | 81.67 | 62.61 | 93.27 | 53.59 | 44.57 | 67.14 |
| INT4 | +FAQ | 83.06 | 63.20 | 93.20 | 56.59 | 45.29 | 68.27 |
| INT4 | AWQ | 79.58 | 63.12 | 92.85 | 53.44 | 45.15 | 66.83 |
| INT4 | +FAQ | 81.46 | 64.9 | 93.7 | 55.54 | 45.43 | 68.21 |
| INT4 | SPQR | 79.79 | 61.15 | 91.9 | 52.69 | 40.29 | 65.16 |
| INT4 | +FAQ | 81.25 | 60.22 | 93.5 | 56.89 | 43.72 | 67.12 |
| INT4 | GPTAQ | 80.42 | 64.48 | 93.2 | 54.94 | 45.43 | 67.69 |
| INT4 | +FAQ | 80.83 | 64.79 | 93.1 | 55.84 | 45.57 | 68.03 |
| AVG | Quant | 81.19 | 63.91 | 92.89 | 55.59 | 45.65 | 67.85 |
| AVG | +FAQ | 82.31 | 64.81 | 93.28 | 56.97 | 46.34 | 68.74 |

**Table 8 (p.14), Qwen3-30B-A3B, general tasks per benchmark:**

| Bits | Method | ARC_c | ARC_e | BoolQ | HellaS. | Lam. | OBQA | PIQA | SIQA | WinoG. | IFEval | MGSM | IncL. | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | - | 52.39 | 79.50 | 88.62 | 59.61 | 63.89 | 34.40 | 79.38 | 43.14 | 70.09 | 85.58 | 61.57 | 84.04 | 66.85 |
| INT8 | GPTQ | 52.65 | 79.59 | 87.92 | 58.76 | 63.65 | 33.80 | 79.05 | 42.99 | 70.40 | 84.66 | 61.40 | 83.67 | 66.54 |
| INT8 | +FAQ | 52.74 | 79.65 | 88.15 | 58.78 | 63.65 | 34.90 | 79.55 | 43.76 | 70.80 | 84.20 | 61.40 | 84.13 | 66.81 |
| INT4 | GPTQ | 51.96 | 77.61 | 87.77 | 58.16 | 62.00 | 33.80 | 78.84 | 43.35 | 68.82 | 82.26 | 59.53 | 80.28 | 65.36 |
| INT4 | +FAQ | 50.51 | 77.95 | 88.69 | 58.65 | 61.81 | 33.40 | 78.94 | 42.89 | 70.17 | 82.81 | 58.17 | 82.39 | 65.53 |
| INT4 | SPQR | 50.77 | 78.03 | 87.83 | 58.02 | 61.42 | 33.60 | 78.40 | 42.48 | 68.51 | 82.44 | 60.03 | 79.63 | 65.10 |
| INT4 | +FAQ | 51.54 | 78.70 | 87.83 | 57.88 | 60.26 | 32.40 | 78.67 | 42.84 | 68.90 | 83.55 | 60.43 | 81.28 | 65.36 |
| AVERAGE | Quant | 51.79 | 78.41 | 87.84 | 58.31 | 62.36 | 33.73 | 78.76 | 42.94 | 69.24 | 83.12 | 60.32 | 81.19 | 65.67 |
| AVERAGE | +FAQ | 51.60 | 78.77 | 88.22 | 58.44 | 61.91 | 33.57 | 79.05 | 43.16 | 69.96 | 83.52 | 60.00 | 82.60 | 65.90 |

**Table 9 (p.14), Qwen3-30B-A3B, specialized tasks per benchmark:**

| Bits | Method | AIME'24 | AIME'25 | Math-500 | LiveCodeBench_v5 | LiveCodeBench_v6 | Avg |
|---|---|---|---|---|---|---|---|
| BF16 | - | 81.67 | 71.88 | 95.40 | 63.47 | 59.43 | 74.37 |
| INT8 | GPTQ | 79.72 | 68.06 | 94.85 | 59.28 | 55.58 | 71.50 |
| INT8 | +FAQ | 80.56 | 70.11 | 94.85 | 60.48 | 55.43 | 72.28 |
| INT4 | GPTQ | 79.38 | 69.17 | 94.75 | 60.63 | 53.72 | 71.53 |
| INT4 | +FAQ | 79.79 | 70.21 | 94.68 | 59.88 | 54.36 | 71.78 |
| INT4 | SPQR | 80.32 | 68.23 | 94.70 | 57.78 | 52.43 | 70.69 |
| INT4 | +FAQ | 80.00 | 68.44 | 95.50 | 61.08 | 53.29 | 71.66 |
| AVG | Quant | 79.81 | 68.49 | 94.77 | 59.23 | 53.91 | 71.24 |
| AVG | +FAQ | 80.12 | 69.59 | 95.01 | 60.48 | 54.36 | 71.91 |

**Table 10 (p.14), Llama3.1-8B-Instruct, general tasks, generator Llama3-405B.** Only general tasks are reported for this model: no perplexity, no specialized tasks.

| Bits | Method | ARC_c | ARC_e | BoolQ | HellaS. | Lam. | OBQA | PIQA | SIQA | WinoG. | IFEval | MGSM | IncL. | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | - | 53.67 | 82.24 | 85.38 | 59.78 | 78.38 | 36.20 | 80.30 | 42.32 | 70.40 | 73.75 | 59.30 | 54.68 | 64.70 |
| INT8 | GPTQ | 53.67 | 82.49 | 85.32 | 59.76 | 78.34 | 35.80 | 80.20 | 42.37 | 70.48 | 73.38 | 58.50 | 54.50 | 64.57 |
| INT8 | +FAQ | 53.88 | 82.45 | 85.23 | 59.81 | 78.38 | 35.50 | 80.15 | 42.20 | 70.32 | 74.40 | 58.82 | 55.05 | 64.68 |
| INT4 | GPTQ | 50.17 | 81.14 | 83.76 | 58.61 | 77.78 | 33.80 | 79.49 | 41.66 | 69.61 | 70.06 | 55.77 | 52.66 | 62.88 |
| INT4 | +FAQ | 49.49 | 80.72 | 84.68 | 58.97 | 77.06 | 33.20 | 79.16 | 41.97 | 70.40 | 71.35 | 57.70 | 51.56 | 63.02 |
| INT4 | GPTAQ | 50.60 | 80.56 | 84.34 | 58.83 | 77.97 | 34.00 | 79.43 | 40.38 | 70.01 | 71.90 | 56.60 | 50.28 | 62.91 |
| INT4 | +FAQ | 49.74 | 80.62 | 83.54 | 58.85 | 76.91 | 35.40 | 79.03 | 41.94 | 69.42 | 73.11 | 56.22 | 53.67 | 63.20 |
| AVERAGE | Quant | 51.48 | 81.40 | 84.47 | 59.07 | 78.03 | 34.53 | 79.71 | 41.47 | 70.03 | 71.78 | 56.96 | 52.48 | 63.45 |
| AVERAGE | +FAQ | 51.04 | 81.26 | 84.48 | 59.21 | 77.45 | 34.70 | 79.45 | 42.04 | 70.05 | 72.95 | 57.58 | 53.43 | 63.64 |

**Table 11 (p.15), w8a8-int8, pass@1:**

| Model | Method | AIME'24 | Math-500 | LiveCodeBench_v5 | Avg |
|---|---|---|---|---|---|
| DeepSeek-R1 | BF16 | 86.25 | 95.73 | 72.75 | 84.91 |
| DeepSeek-R1 | w8a8-int8 | 81.67 | 95.38 | 71.26 | 82.77 |
| DeepSeek-R1 | +FAQ (self-generated) | 83.47 | 95.69 | 72.16 | 83.77 |
| Qwen3-8B | BF16 | 83.33 | 95.20 | 58.08 | 78.87 |
| Qwen3-8B | w8a8-int8 | 74.33 | 94.33 | 54.67 | 74.44 |
| Qwen3-8B | +FAQ-8B (self-generated) | 75.0 | 94.60 | 55.09 | 74.90 |
| Qwen3-8B | +FAQ-235B | 76.36 | 94.53 | 55.61 | 75.5 |

[verifier] The words in parentheses in the Method column are annotations taken from the text (p.13) and the table caption, not printed row labels; the paper prints "+FAQ" and "+FAQ-8B".

Which PTQ algorithm produces w8a8-int8 is not stated. The Qwen3-8B rows do not match either INT8 pair in Table 3 (AIME'24 is 74.33 here against 76.3 for GPTQ and 74.6 for GPTAQ), so these rows come from a different quantization recipe or from a separate set of runs; the paper does not say which (mine) [verifier: the first pass stated the different recipe as fact].

**Cell tallies for the appendix tables ([verifier], mine; second row of each pair against the first).** Table 6: +qw is higher than +ds in 39 of 72 task cells and lower in 33. OBQA is lower in all six pairs, BoolQ and MGSM in five; LAMBADA and IFEval are higher in all six. On the AVERAGE row +qw is lower on 6 of 12 tasks. Table 7: 24 of 30 higher, 6 lower. Table 8: 24 of 36 higher, 3 tied, 9 lower; IFEval falls for GPTQ INT8 (84.66 to 84.20). Table 9: 10 of 15 higher, 1 tied, 4 lower. Table 10: 18 of 36 higher and 18 lower; PIQA is lower in all three pairs, HellaSwag and IFEval higher in all three; on the AVERAGE row FAQ is lower on 4 of 12 tasks (ARC_c, ARC_e, LAMBADA, PIQA). IFEval improves in 11 of the 12 FAQ-versus-seed pairs of Tables 2, 8 and 10.

**Figures.** Fig. 2 (p.4) prints GRMC 63.7 and SDC 67 under the original sample (labelled Sharp) and GRMC 63.9 and SDC 68 under the refined sample (labelled Smooth), i.e. the AVG rows of Tables 2-3. Fig. 3 (p.5) plots the twelve Qwen3-8B configurations with the general-task average on x and the math/code average on y; its caption claims every method moves up and to the right with FAQ.

[verifier] Marker centres read from the embedded Fig. 3 image, against the unrounded means of the printed cells of Tables 2-3 (mine; pixel reading, good to about 0.02):

| Marker | Fig. 3 baseline (x, y) | Fig. 3 +FAQ (x, y) | Tables baseline (GRMC, SDC) | Tables +FAQ (GRMC, SDC) |
|---|---|---|---|---|
| GPTQ-INT8 | 64.46, 69.05 | 64.58, 69.17 | 64.47, 69.06 | 64.60, 69.18 |
| GPTAQ-INT8 | 64.59, 68.01 | 64.69, 69.61 | 64.59, 68.02 | 64.69, 69.60 |
| GPTQ-INT4 | 63.28, 65.34 | 63.20, 66.75 | 63.28, 65.36 | 63.21, 66.76 |
| AWQ-INT4 | 63.52, 66.64 | 63.70, 67.85 | 63.51, 66.64 | 63.68, 67.86 |
| SPQR-INT4 | 63.24, 66.64 | 63.28, 67.85 | 63.24, 66.08 | 63.28, 67.46 |
| GPTAQ-INT4 | 63.00, 66.95 | 63.66, 67.15 | 63.00, 66.94 | 63.67, 67.14 |

Ten of the twelve markers match the tables to within 0.03. The two SPQR markers have the right x but are drawn at exactly the AWQ heights (66.64 and 67.85) instead of Table 3's 66.1 and 67.5. The 1.4-point SPQR gain quoted in the text (p.7) agrees with the table, so the figure is the likelier slip. In the figure itself GPTQ-INT4 moves left with FAQ (63.28 to 63.20). The two activation thumbnails in Fig. 2 are the Fig. 4(a) pair again (see Ablations, item 6).

### Checks on the printed numbers (mine)

- Every Avg column and AVG row reproduces from the printed cells to within 0.1. AVG rows pool all quantized configurations, INT8 and INT4 together. Four entries are 0.1 off the mean of their printed cells, which is rounding of unrounded inputs: Table 3 Avg for GPTQ INT4 (65.3 vs 65.36), GPTAQ INT4 (67.0 vs 66.94) and GPTAQ INT4 +FAQ (67.2 vs 67.14), and the Table 2 AVG cell for PIQA Quant (76.2 vs 76.27).
- Main-text tables and appendix tables differ in the last digit for the same quantity: GRMC 60.77 (Table 4) vs 60.78 (Table 6); SDC 68.26 / 68.20 / 67.11 / 67.84 (Table 4) vs 68.27 / 68.21 / 67.12 / 67.85 (Table 7); GRMC 66.55 and 65.37 (Table 5) vs 66.54 and 65.36 (Table 8); SDC 72.29 (Table 5) vs 72.28 (Table 9).
- The headline loss reductions do not follow from the tables by the obvious calculation, (FAQ - Quant) / (BF16 - Quant) on the averages:

| Model, metric (table) | BF16 | Quant | +FAQ | Loss before | Loss after | Reduction |
|---|---|---|---|---|---|---|
| Qwen3-8B GRMC (T2) | 64.7 | 63.7 | 63.9 | 1.0 | 0.8 | 20% |
| Qwen3-8B SDC (T3) | 73.2 | 67.0 | 68.0 | 6.2 | 5.2 | 16.1% |
| Qwen3-30B-A3B GRMC (T5) | 66.85 | 65.67 | 65.90 | 1.18 | 0.95 | 19.5% |
| Qwen3-30B-A3B SDC (T5) | 74.37 | 71.24 | 71.91 | 3.13 | 2.46 | 21.4% |
| Llama3.1-8B-Instruct GRMC (T10) | 64.70 | 63.45 | 63.64 | 1.25 | 1.06 | 15.2% |
| Distilled, +qw vs +ds, GRMC (T4) | 60.64 | 59.27 | 59.46 | 1.37 | 1.18 | 13.9% |
| Distilled, +qw vs +ds, SDC (T4) | 71.57 | 67.84 | 68.74 | 3.73 | 2.83 | 24.1% |
| DeepSeek-R1 w8a8, self (T11) | 84.91 | 82.77 | 83.77 | 2.14 | 1.14 | 46.7% |
| Qwen3-8B w8a8, FAQ-235B (T11) | 78.87 | 74.44 | 75.5 | 4.43 | 3.37 | 23.9% |
| Qwen3-8B w8a8, FAQ-8B (T11) | 78.87 | 74.44 | 74.90 | 4.43 | 3.97 | 10.4% |

  With unrounded row means for Table 2 the first line is 16.4% (loss 1.051 to 0.879).
- **28.5% (p.1, p.2, p.6).** Sec. 5.2.2 presents it as the average reduction of general-task accuracy loss in Table 2 (p.6). One aggregation that lands near it is the mean of the six per-configuration relative reductions: 50.0% (GPTQ INT8), 70.6% (GPTAQ INT8), -5.2% (GPTQ INT4), 13.6% (AWQ INT4), 2.8% (SPQR INT4), 38.5% (GPTAQ INT4), mean 28.4% from the one-decimal cells. If that is the source, the figure is carried by the two INT8 rows, where the whole loss is 0.27 and 0.14 points and FAQ moves the average by 0.13 and 0.10 points. [verifier] The first pass called this the only aggregation that lands near 28.5%. A second lands as near: the mean over the 12 tasks of the relative reduction on the AVG rows is 28.3% (ARC_c -7.7, ARC_e -7.7, BoolQ 20.0, HellaSwag 0.0, LAMBADA 21.4, OBQA 14.3, PIQA 100.0, SIQA 14.3, WinoGrande 125.0, IFEval 30.4, MGSM 33.3, INCLUDE -4.3), carried by PIQA and WinoGrande, where the whole loss is 0.4 points. The printed digits cannot tell the two apart; both are means of ratios with near-zero denominators. This is my reconstruction; the paper does not define the calculation. The abstract and the contribution list word it as an upper bound (up to 28.5%), Sec. 5.2.2 as an average. [verifier] It is not a maximum in the paper's own tables either: single Table 2 pairs reach 50% and 71%, and the DeepSeek-R1 line above gives 46.7%.
- **22% (p.7).** The 22% loss reduction claimed for Table 3 comes out as 16.1% by the aggregate calculation and 15.5% as a mean of per-configuration reductions. I could not reproduce 22% from Table 3. [verifier] Confirmed, with more variants: 15.8% as a mean of per-configuration reductions taken from the printed Avg column, 18.3% and 15.2% by the aggregate calculation restricted to the INT8 pairs and to the INT4 pairs, 18.7% as a mean of the five per-benchmark reductions on the AVG rows. The nearest value in the paper is the Qwen3-30B-A3B SDC line above (21.4%).

## Ablations and sensitivity

1. **Family vs knowledge teacher (Sec. 5.3.1, pp.7-8; Tables 4, 6, 7).** On the distilled model, data from Qwen3-235B-A22B (+qw) beats data from DeepSeek-R1 (+ds): SDC 68.74 vs 67.84, GRMC 59.46 vs 59.27, LAMBADA perplexity 29.37 vs 31.77 on average. Per row (mine): +qw is ahead on SDC and on GRMC in all six configurations, though by 0.1 or less on GRMC in four of them; on LAMBADA perplexity in all six, with INT4 gaps of 2.05 to 4.84; on Wiki2 in four, tied in one, behind in one; on C4 in three of six, and the C4 average favours +ds (42.91 vs 42.93). The paper reads this as evidence that shared developmental lineage matters more than where the model's knowledge came from, and attributes it to what it calls distributional homology (p.8). There is no seed-data baseline for this model, so the table cannot say whether either regenerated set helps.
2. **Generator size (App. A.4.2, p.15; Table 11; Fig. 5, p.16).** Qwen3-8B at w8a8: baseline 74.44, self-generated 74.90, Qwen3-235B 75.5 (three-task average). The larger generator is ahead on AIME'24 (76.36 vs 75.0) and LiveCodeBench_v5 (55.61 vs 55.09) and behind on Math-500 (94.53 vs 94.60). Fig. 5 shows Layer-23 attention O-proj activation surfaces under seed data, self-regenerated data and 235B-regenerated data; the caption describes the last as the smoothest. [verifier] The self-regenerated panel (b) is much closer to the seed panel (a) than to (c): the caption itself sets (c) against both, and a count of warm-coloured pixels gives 27%, 20% and 1% of the drawn surface for (a), (b), (c) (mine; a rough proxy, since each panel has its own colour scale, though all three print the same 0 to 6 range). Table 11 nevertheless credits self-regenerated data with +0.46, which the text calls substantial (p.15). On the paper's own figure that gain, if real, comes without visible smoothing.
3. **Other families (App. A.4.1, pp.13-15).** Llama3.1-8B-Instruct with Llama3-405B data: GRMC average 63.45 to 63.64; per pair +0.11 (GPTQ INT8), +0.14 (GPTQ INT4), +0.29 (GPTAQ INT4) (Table 10). DeepSeek-R1 with self-generated data at w8a8: 82.77 to 83.77 (Table 11). [verifier] At the cell level Table 10 is an even split, 18 task cells higher and 18 lower. The +0.19 on the AVERAGE row is carried by IFEval (+1.17), INCLUDE (+0.95), MGSM (+0.62) and SIQA (+0.57), against falls on LAMBADA (-0.58), ARC_c (-0.44), PIQA (-0.26) and ARC_e (-0.14).
4. **MoE target (Sec. 5.3.2, p.8; Tables 5, 8, 9).** Qwen3-30B-A3B: GRMC 65.67 to 65.90, SDC 71.24 to 71.91. The perplexity gains are almost entirely the SPQR row (Wiki2 13.08 to 11.83, C4 40.49 to 34.81); the two GPTQ rows change by 0.04 or less on Wiki2.
5. **Bit width (mine, from Tables 2-3).** Qwen3-8B mean GRMC gain: +0.1 at INT8 (two pairs), +0.23 at INT4 (four pairs: -0.1, +0.2, +0.1, +0.7). Mean SDC gain: +0.85 at INT8 (+0.1, +1.6), +1.1 at INT4 (+1.5, +1.3, +1.4, +0.2). Nothing below 4 bits is tested.
6. **Activation plots (Fig. 4, p.16).** Four baseline/FAQ pairs at the input of the attention O-proj in Qwen3-8B. Printed axes are `in_features` (ticks 0 to 4000) and `out_features` (ticks 0 to 1000); the vertical axis has no readable label [verifier: the first pass said it has no label; one exists but is cut off at the right edge of the embedded images, and a few pixels of it show in the (c) panels]. Top printed vertical ticks, baseline then FAQ: (a) 6 and 6; (b) 4.0 and 4.0; (c) 20.0 and 17.5; (d) 60 and 50. All three Fig. 5 panels have a top printed tick of 6. The layer index is given only for Fig. 5 (Layer 23). The two panels of Fig. 4(a) are the same images as Fig. 5(a) and 5(c) (mine: pixel comparison of the embedded images gives a mean absolute difference under 1 grey level, against 5 to 8 for non-matching panels), so pair (a) is Layer 23; the layers of (b)-(d) are not stated. [verifier] Re-run on the extracted images: 0.7 and 0.6 for the two matching pairs, 4.9 to 10.5 for every pair of distinct panels (images resized to a common 440 x 439). The two activation thumbnails in Fig. 2 (p.4) are the same pair a third time (0.6 and 0.3 against Fig. 4(a)). The paper therefore shows nine distinct activation images in all: the eight of Fig. 4 and the self-regenerated panel of Fig. 5.

**Not ablated**: chain-of-thought vs plain answers; three candidates vs one; judge selection vs a random candidate; chat template vs raw text; number of samples (256 only); sample length; the seed dataset; quantization seeds; a large generator from a different family on base Qwen3-8B; a same-size in-family generator, apart from the w8a8 self-generation run.

## Limitations

**Stated by the authors (Limitations, p.9).** Results can depend on choices in the regeneration step, with prompting strategy, temperature and candidate selection named. INT4 is described as inherently volatile, so small fluctuations can appear in edge cases, MGSM being the example. Adaptive calibration strategies are suggested as future work. Sec. 5.2.2 (p.6) also concedes a 0.1-point average dip for GPTQ INT4.

**My own.**

*Evidence and statistics*
- No variance, standard deviation or confidence interval anywhere, although every score is a mean of 4 to 8 runs, or 32 to 64 for AIME (pp.12-13). It is not stated whether quantization was repeated with different calibration draws or seeds, or only the evaluation was repeated [verifier: the wording on p.12, that each model-method configuration is evaluated 4 to 8 times, points to repeated evaluation of one quantized model]. Perplexity is deterministic for a fixed model, so repeating only the evaluation would add nothing there (mine).
- The tables contain their own noise estimate. Quantized models beat BF16 in several cells: distilled-model IFEval is 73.01 at BF16 against 75.48 and 75.79 at INT8 (Table 6); Qwen3-8B MGSM is 54.6 at BF16 against 56.4 for GPTQ INT4 and 56.6 for AWQ INT4 +FAQ (Table 2); distilled-model GRMC is 60.64 at BF16 against 60.74 and 60.78 for INT8 GPTQ (Table 6). Gaps of that size are implausible as real gains from quantization [verifier: softened from "cannot be"; the paper gives no variance by which to judge them], so GRMC differences of 0.1 to 0.2 points, which is most of what Table 2 shows, are inside the noise.
- Bit-width ordering is violated on the specialized tasks. Qwen3-8B loses 4.1 and 5.2 SDC points at INT8 (69.1 and 68.0 vs 73.2, Table 3) while INT8 perplexity equals BF16 to within 0.02 on Wiki2 (Table 1) and GRMC drops by 0.1 to 0.2 (Table 2). GPTAQ INT4 scores 78.3 on AIME'24, above both INT8 baselines (76.3, 74.6). On Qwen3-30B-A3B, GPTQ INT4 SDC (71.53) is above GPTQ INT8 (71.50) (Table 9). The paper does not discuss these inversions. [verifier] It is not silent on the underlying noise: it calls these benchmarks highly sensitive to precision loss (p.7) and gives the high variance of complex reasoning tasks as its reason for running AIME 32 to 64 times (p.12). It concedes the noise without reporting its size. Either SDC run-to-run noise is several points or the INT8 pipeline has a problem; in both cases a 1-point SDC gain is hard to interpret. [FROM MEMORY] AIME has 30 problems per year, so one problem is 3.3 points.
- The largest single-cell moves point both ways: AIME'25 falls 5.4 points with FAQ for GPTQ INT8 (68.3 to 62.9) and rises 7.5 for GPTQ INT4 (59.2 to 66.7) (Table 3).
- The 22% headline figure is not reproducible from the tables, and 28.5% only as a mean of ratios that the paper never defines (see Checks) [verifier: reworded; the first pass called both irreproducible here, against its own Checks section].

*Claims the tables do not support*
- Sec. 5.2.1 (p.6) says "The average (AVG) PPL across all three benchmarks is consistently reduced with FAQ". LAMBADA goes up, 6.86 to 6.91, and the paper's own bolding marks the baseline as better (Table 1). FAQ worsens LAMBADA for AWQ (6.90 to 7.16) and SPQR (7.37 to 8.03). [verifier] A kinder reading exists: taken as one mean over the three benchmarks, the AVG rows do fall, 20.40 to 19.71 (mine). That mean is dominated by C4 and by the SPQR row, and the same three-benchmark mean rises for AWQ INT4 (19.47 to 19.50), so "consistently" fails under either reading.
- The average perplexity gain is mostly one row. SPQR supplies 85% of the Wiki2 gain and 94% of the C4 gain in Table 1's AVG row (mine: 1.45 of a summed 1.70, and 10.43 of 11.06). Without SPQR the mean changes are -0.05 (Wiki2) and -0.13 (C4).
- The SPQR baseline looks unhealthy: Wiki2 16.40 and C4 56.70 against 12.80 to 13.10 and 38.72 to 39.17 for the other INT4 methods (Table 1), yet its GRMC (63.2) and SDC (66.1) are ordinary. SpQR's own paper presents it as near-lossless with small groups of 8 to 32 and 16-bit outliers (`SpQR.md`); SPQR at INT4 with group size 128 (p.11) is not that configuration and is not described.
- The Table 4 caption says +qw beats +ds consistently. It does not on the C4 average (42.93 vs 42.91) nor in four individual perplexity cells.
- The GPTQ INT4 dip is traced to MGSM alone (p.6). In Table 2, INCLUDE also falls 1.5, ARC_c 0.9, BoolQ 0.5 and WinoGrande 0.3. The MGSM baseline it falls from (56.4) is above BF16 (54.6), so the drop looks more like regression from a lucky baseline than evidence for the paper's hypothesis that regeneration disturbed outlier features needed for numerical reasoning [verifier: softened from a flat statement; without run-to-run variance neither reading can be established].
- Fig. 3's caption claims a uniform shift up and to the right (p.5). GPTQ INT4 moves left on the general-task axis (63.3 to 63.2, Table 2).
- Sec. 5.2.2 singles out IFEval and MGSM as the tasks that benefit most (p.6). IFEval improves in all six pairs; MGSM improves in four and falls in two (-2.7, -1.5).
- App. A.4.2 (p.15) describes self-generation as a substantial improvement and the larger generator as consistently better. The numbers are +0.46 on a three-task average, and Math-500 is lower with the larger generator.
- Sec. 5.3.2 (p.8) reports the MoE result with the wrong numbers. The average SDC gain it quotes (67.84 to 68.74) and the per-method gains (SPQR 65.16 to 67.11, GPTQ 67.14 to 68.26) are the distilled-model values from Table 4. Table 5 gives 71.24 to 71.91, SPQR 70.69 to 71.66 and GPTQ INT4 71.53 to 71.78.
- [verifier] Sec. 5.2.3 (p.7) reports consistent gains on individual benchmarks, naming AIME and LiveCodeBench, and says the benefit is most evident at INT4; the Table 3 caption repeats both points. In Table 3, AIME'24 falls in two of six pairs (GPTQ INT4 -0.9, GPTAQ INT4 -3.3), AIME'25 in one (GPTQ INT8 -5.4) and LiveCodeBench v5 in one (GPTQ INT4 -0.6). The largest SDC gain is at INT8 (GPTAQ, +1.6), GPTAQ INT4 gains 0.2, and the mean gain is 1.1 at INT4 against 0.85 at INT8.
- [verifier] App. A.4.1 (pp.13-14) says FAQ consistently enhances Llama3.1-8B-Instruct. The three averages rise by 0.11 to 0.29, but the task cells split 18 higher to 18 lower (Table 10).
- Other slips: [verifier] Fig. 3 draws the two SPQR markers at the AWQ values of the math/code average (66.6 and 67.9) instead of Table 3's 66.1 and 67.5 (p.5; see Figures); the reference list carries BRECQ twice, as Li et al. 2021a and 2021b (p.10). From the first pass: Table 7 rows are labelled GPTQ / +FAQ but hold the +ds / +qw data; App. A.2 points to Subsection 4.3 for what is Sec. 5.3 (p.12); App. A.3 names the serving listings as Listing 4 and a blank (p.12); Sec. 4.1 says the elder sibling shares its architecture with the target (p.4) while Sec. 5.3.1 stresses that the generators are MoE and the student dense (pp.7-8).

*Unmatched or unspecified comparison*
- The seed calibration set is never identified, nor its format. FAQ samples are a chat-templated question plus a chain-of-thought answer; if the baseline is raw or differently formatted text, the comparison mixes content, length, template and style. No arm isolates any of these.
- The generative benchmarks run with the chat template: IFEval (Listing 2) and the specialized tasks, the latter with thinking enabled (Listing 3, p.17). [verifier: narrowed. The first pass said evaluation as a whole runs with the template and thinking. Perplexity and, per A.3.1 (p.13), every general task other than IFEval and MGSM are log-likelihood evaluations, and Listing 1 (p.16) sends perplexity to the plain completions endpoint; Listing 2 does not set thinking.] Regenerated data therefore move the calibration distribution toward the evaluation distribution of those benchmarks. That is not test leakage in the strict sense, but it is a simpler explanation than family awareness, and IFEval, a chat-format generation task, is the one task that improves in every pair of Table 2. [verifier] The tallies show the same split: in Table 2 the two `generate_until` tasks (IFEval, MGSM) improve in 10 of 12 cells, the ten log-likelihood tasks in 32 of 60 with 5 ties; in Table 10, 5 of 6 against 13 of 30. Table 8 does not show it (3 of 6 with 1 tie against 21 of 30 with 2 ties). Whether seed queries overlap any benchmark cannot be checked because the seed set is unnamed.
- The family claim rests on one contrast on one model (Table 4), with no seed baseline, no control for answer length or style, and a target that is itself a Qwen3-8B fine-tune. The second listed contribution, that family priors can outweigh broader architectural similarity (p.2), has no other support. The Llama experiment has only an in-family generator.
- Sec. 4.1 (p.4) says regenerated data should drive the target in a representative way, outliers included; the rest of the paper sells outlier suppression (p.3; Fig. 4 caption, p.16). The two goals conflict, and suppressing outliers in calibration data does not suppress them at inference.

*Mechanism*
- The only mechanistic evidence is Figs. 4-5: qualitative surfaces at one module type, with no statistic (kurtosis, max-to-median ratio, per-channel range), no count of layers examined, and no measurement of quantization error against smoothness. What the `out_features` axis indexes in an activation plot is not explained. Fig. 5's caption describes all panels as the same quantized target model with only the calibration data varied, which leaves unclear whether the inputs or the models differ between panels. In Fig. 4(d) the top printed vertical tick is still 50 under FAQ data against 60 for the baseline, so large-magnitude structure remains.
- [verifier] The mechanism is stated in two incompatible ways. Sec. 5.2.3 (p.7) calls it the core hypothesis: complex reasoning relies on high-magnitude activations, and FAQ protects them by taming their distribution in the calibration data. One page earlier (p.6) the GPTQ INT4 dip is explained by that same smoothing having altered outlier features MGSM needed. One mechanism is used to explain both a gain and a loss, and neither statement is tested.
- [verifier] The premise that family members share activation behaviour is never measured. The introduction asserts that models of one lineage show substantial activation agreement (p.2), and Sec. 4.1 says the elder sibling implicitly encodes the target's activation dynamics, pointing to Fig. 5 (p.4). Fig. 5 shows only the target model under three calibration sets. No activation of an elder sibling and no cross-model comparison appears anywhere in the paper.
- [verifier] The one case where the paper shows both a picture and a score for the same data cuts against smoothness as the cause: self-regenerated data leave the Fig. 5 surface much closer to the seed panel than to the 235B panel, yet Table 11 reports a gain for them (Ablations, item 2).
- The perplexity metric is not defined. [FROM MEMORY] The lm_eval `wikitext` task reports word perplexity by default, which would explain BF16 values of 12.20 (Wiki2) and 36.37 (C4); if so these numbers are not comparable with the token-level perplexities in most PTQ papers. [verifier] The task names themselves are in the paper: Listing 1 runs lm_eval on `wikitext` and `c4` (p.16). Which metric those tasks return is not.

*Cost and scope*
- Generation and judging overhead is unreported, yet the method needs a 235B-class model in the loop. The introduction motivates the work partly by privacy constraints on calibration data (p.2), but FAQ still needs seed queries and sends them to a larger model.
- Only INT8 and INT4. No 3-bit or 2-bit results, the regime where this project's other notes find calibration data matter most (`FragCal.md`).

## Relation to other work in this project

- **GPTAQ (`GPTQv2.md`).** FAQ borrows GPTAQ's symmetric vs asymmetric framing (Eq. 1-2) but changes no algorithm. Its tables are an independent data point for GPTAQ vs GPTQ on Qwen3-8B at INT4 with group size 128: Wiki2 13.01 vs 13.10 and SDC 67.0 vs 65.3 favour GPTAQ, C4 39.17 vs 38.97 and GRMC 63.0 vs 63.3 favour GPTQ (Tables 1-3). That is consistent with the GPTAQ note's finding that 4-bit gains are small, and weaker than GPTAQ's own headline.
- **Low calibration sensitivity at 4 bits (`CalibrationOutliers.md`, `ZipCal.md`, `TaskStratifiedScaling.md`).** Paglieri et al. report that modern LLMs at W4A16 are insensitive to calibration quality, content and language. ZipCal's selection effects at W4A16 sit inside seed noise. The scaling-law study on Qwen3 with GPTQModel finds a calibration-size exponent whose confidence interval includes zero. FAQ starts from the opposite premise, that calibration data are a core bottleneck for PTQ accuracy (abstract, p.1), but its own GRMC effects (0.1 to 0.2 points) agree with those notes. The part that goes beyond them is the roughly 1-point SDC gain on reasoning benchmarks, which none of those papers test and which FAQ reports without variance.
- **When calibration data do matter (`FragCal.md`).** FragCal finds task-informed calibration helps mainly at 2 bits and for iterative quantizers; at W4 every method's mean change is within 0.08 points, and single-pass GPTQ and AWQ respond little. It uses paired seeds and sign-flip tests. It also warns that gap-closure percentages explode as the baseline approaches full precision, which is how FAQ's 28.5% appears to arise. FragCal's answer-designation control (wrong answers retain about 90% of the gain) suggests the format and type of calibration text matter more than answer correctness, which bears on FAQ's untested judge-selection step.
- **AWQ (`AWQ.md`).** AWQ's Fig. 8(b) argues AWQ is less sensitive to the calibration distribution than GPTQ. FAQ's Table 1 is weakly consistent: AWQ moves by 0.07 (Wiki2) and 0.12 (C4) against 0.15 and 0.35 for GPTQ INT4.
- **Instruction-style calibration and reasoning-model evaluation (`BF16Tradeoffs.md`).** That study says random tokens suffice for INT8 at 8B while INT4 needs higher-quality instruction data than the C4 default, and reports AIME'24 standard deviations larger than most BF16-to-INT4 gaps on DeepSeek-R1 distills. The second supports reading FAQ's AIME columns as noisy. The first would support reading FAQ's gains as instruction-style or CoT-style data against generic text only if the seed set were generic text, and that is not established: the paper calls the baseline data generic (p.3), but Fig. 1 shows a question-answer sample and the seed set is unnamed [verifier: qualified; the first pass drew the inference without the condition].
- **Self-generated data (`LLM-QAT-verified.md`, `QuantizationSurvey.md`).** LLM-QAT trains on text sampled from the full-precision model itself and finds sampled self-generated data generalize better than WikiText or C4. FAQ's self-generation arm (+FAQ-8B, DeepSeek-R1) is the PTQ analogue and is not cited as such. The survey note lists further calibration-data methods (RECAP, OnQ, ZeroQ) that FAQ does not compare against; ZeroQ is cited only in related work (p.2).
- **Token-wise outliers (`PrefixQuant.md`, `IntactKV.md`, `KVSink.md`).** Those notes locate massive activations on a few specific tokens (the initial token and low-semantic tokens). That offers a token-level explanation for FAQ's smoother surfaces: wrapping samples in a chat template and replacing the text changes which tokens appear and where. FAQ does not check where its spikes sit.
- **Random-token calibration (`FPTQ-verified.md`).** Random tokens match Pile calibration within noise at W8A8 / W4A8 there, again pointing to low calibration sensitivity at these bit widths. FAQ cites FPTQuant (van Breugel et al., 2025), a different paper from the FPTQ in this project.
- **SpQR (`SpQR.md`).** FAQ's SPQR rows contradict SpQR's positioning as the most accurate method at matched bits; here it is the worst INT4 method on perplexity by a wide margin (Table 1; also Table 5 on Qwen3-30B-A3B), which suggests a configuration or implementation difference (mine) [verifier: softened from "most likely a configuration issue"; the paper gives no SpQR settings from which to tell].

What FAQ adds: a concrete recipe for LLM-regenerated calibration text; results on Qwen3 thinking-mode models with AIME, MATH-500 and LiveCodeBench as PTQ metrics (the `BF16Tradeoffs.md` note has AIME and MATH-500 only for DeepSeek-R1 distills); and tables that show those metrics dropping several points at INT8 while perplexity is flat, with no comment beyond the general remark that such benchmarks are sensitive to precision loss (p.7) [verifier: qualified]. What it contradicts: the low-sensitivity line above, but only on reasoning benchmarks and without the statistics needed to settle it.

## Open questions and research hooks

1. **Paired-seed replication.** For Qwen3-8B at INT4, quantize K times per arm with different calibration draws (seed data, self-regenerated, elder-regenerated, other-family-regenerated) and report paired differences with intervals. Does the 1-point SDC gain survive?
2. **Format factorial.** Arms: raw seed text; seed question plus original answer in chat template; regenerated answer without template; regenerated answer with template; with and without chain-of-thought; all length-matched in tokens. Which factor carries the gain?
3. **Judge ablation.** Judge-best vs random vs judge-worst candidate. FragCal's wrong-answer result predicts little difference.
4. **Cross-family control on a base model.** Calibrate Qwen3-8B on Llama-405B or DeepSeek-R1 text, and Llama3.1-8B on Qwen3-235B text. This is the missing test of the family hypothesis.
5. **Match, not smoothness.** Measure $\|H_{\text{cal}} - H_{\text{inf}}\|_F / \|H_{\text{inf}}\|_F$ per layer, with $H_{\text{inf}}$ from held-out thinking-mode generations, for each calibration set. Does distance to $H_{\text{inf}}$ predict downstream change better than a smoothness statistic such as kurtosis?
6. **Where are the spikes?** Attribute Fig. 4-style peaks to token positions and identities. If they sit on the first token or template tokens, the effect is a formatting artifact, and a prefix or template fix would reproduce it without any generator.
7. **Typicality hypothesis.** [FROM MEMORY] Model-generated text tends to have lower perplexity under language models than human text. Test whether the target model's perplexity on each calibration set predicts both activation spikiness and PTQ outcome; if so, any fluent LLM text, including the target's own, should do.
8. **Low bits.** Repeat at W3 and W2 with GPTQ, GPTAQ and an iterative method, where calibration sensitivity is established.
9. **Activation quantization.** The scale/zero-point argument is literal only for static activation ranges. Does regenerated data help W8A8 or W4A8 static quantization more than weight-only? Table 11 hints at this but names no method.
10. **INT8 on reasoning benchmarks.** Is the 4 to 5 point SDC loss at INT8 with flat perplexity (Tables 1, 3) real? A BF16-vs-BF16 rerun with the same sampling settings would give the noise floor. If the loss is real it is a stronger finding than FAQ itself and argues against perplexity-only evaluation.
11. **LAMBADA sensitivity.** On the distilled model, INT4 LAMBADA perplexity moves from about 34 to about 30 with the generator while Wiki2 and C4 barely move (Table 4). Why is LAMBADA the sensitive corpus? [verifier] The distilled model is already far from the base model on LAMBADA at full precision: perplexity 27.32 against 6.19, accuracy 36.89 against 61.6 (Tables 1, 2, 4, 6). The paper's second headline number for the family claim (29.37 vs 31.77, p.8) therefore sits on a corpus where this model is in an unusual regime before any quantization.
12. **Coverage risk.** If calibration text under-represents the inputs that trigger outliers (other languages, code, long contexts), does a model calibrated on smooth data lose more on exactly those inputs?

## Reproducibility

- **Given**: group_size 128 and 256 calibration samples (p.11); three candidates per query, an example judge (Qwen2.5-72B-Instruct) and chat-template assembly (p.4); generators per experiment (pp.4, 7, 13); library versions (p.13); evaluation commands and sampling settings (Listings 1-3, pp.16-17); serving commands (Listings 4-5, p.17); repeat counts as ranges (pp.12-13); GPU type NVIDIA H20 (p.13). [verifier] Also given: the lm_eval mode per task (`generate_until` for IFEval and MGSM, `loglikelihood_rolling` for the rest; p.13) and `max_length=16384` for the perplexity tasks (Listing 1, p.16).
- **Missing**: code and regenerated data; the seed dataset and its size; generation and judge prompts; generator sampling settings and output length; sample sequence length; all quantizer hyperparameters other than group size (symmetry, damping, clipping, ordering, AWQ grid, SpQR settings); which library ran AWQ, GPTAQ and SPQR; what INT4 and INT8 mean for activations; the algorithm behind w8a8-int8; quantization seeds; the exact number of evaluation runs per cell; per-run variance; the perplexity definition [verifier: "and context length" removed; Listing 1 gives `max_length=16384`]; quantization and generation runtime; number of GPUs. [verifier] Also missing: the generator used for Qwen3-30B-A3B; the lm_eval commands for LAMBADA, MGSM, INCLUDE and the other log-likelihood tasks (Listings 1-2 cover only `wikitext`, `c4` and `ifeval`).
- **Verdict (mine)**: the evaluation side can be approximated from the listings. The method side cannot be reproduced, because the baseline calibration set, the prompts and the quantizer configurations are unspecified.

## Verification log

Independent check of this note against the paper. Sources: the page-marked text `ptq/inbox/text/FAQ.txt` (all 17 pages) and all six chunks under `ptq/inbox/text/2601.11200/`, with every PDF chunk read as rendered pages. Equations 1-5 were compared symbol by symbol with the rendered p.3. All eleven tables were compared number by number with the text layer by script and then against the rendered pages, including the bold marks the note relies on. The images embedded in Figs. 2-5 were extracted from the PDF chunks and viewed at full resolution; Fig. 3 was read by pixel position. Other papers were checked against this project's notes only. No web access. Every passage this pass added or changed carries the tag [verifier].

### Claims checked

About 1,600, all of the note; nothing was sampled. Table cells are counted one by one; for prose the count is a tally of distinct checkable statements.

| Group | Count | Result |
|---|---|---|
| Table cells copied from the paper (Tables 1-11: 45, 195, 90, 75, 45, 195, 90, 117, 54, 117, 28) | 1,051 | all match the paper |
| Header and read coverage | 32 | 2 corrected |
| Core problem | 26 | all confirmed |
| Mathematics: Eqs. 1-5, notation, citations, (mine) derivations | 29 | equations match symbol by symbol; the algebra of the derivations was re-done and holds |
| Algorithm reconstruction and cost | 24 | all confirmed |
| Experimental setup | 61 | 2 corrected |
| Remarks around the results tables and the Figures paragraph | 15 | 2 corrected |
| Derived numbers: per-configuration changes, cell tallies, Avg checks, main-versus-appendix digits, loss reductions, 28.5%, 22% | 133 | all arithmetic reproduced by script; 1 statement corrected |
| Ablations and figure descriptions | 73 | tick values, axis labels and the panel identity confirmed on the extracted images; 1 corrected |
| Limitations | 89 | 6 corrected or softened |
| Relation to other work (against the project notes) | 40 | every figure quoted from another note matches that note; 3 qualified or softened |
| Open questions and reproducibility | 36 | all confirmed apart from the context-length item (correction 4) |

No error was found in any copied table cell, in the five equations, in the author and affiliation list, in any page, table or section reference, or in any (mine) arithmetic. The note's catch that Sec. 5.3.2 quotes Table 4 numbers for the Table 5 model is correct (p.8).

### Corrections

| # | Location in the note | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Header, Venue | The layout "is ACL style", with no source tag | Nothing in the PDF names a venue or a style. The remark is outside knowledge and is now tagged [FROM MEMORY]. | p.9 |
| 2 | Read coverage, Figures and Not recoverable | Fig. 3 coordinates not read because "the same quantities are in Tables 2-3"; its plotted positions listed as not recoverable | Fig. 3 is an embedded raster image, so its twelve marker centres can be read by pixel position. Ten match Tables 2-3. The two SPQR markers are drawn at the AWQ heights (66.64 and 67.85), not at Table 3's 66.1 and 67.5. | p.5, with pp.6-7 |
| 3 | Experimental setup, Generators | "Qwen3-235B-A22B for Qwen targets (p.4, p.7)" | Named for Qwen3-8B (Fig. 2 caption) and for the +qw arm on the distilled model; Table 11 names Qwen3-235B for Qwen3-8B. No generator is named for Qwen3-30B-A3B. | pp.4, 7, 8, 12, 15 |
| 4 | Experimental setup, Evaluation; Reproducibility, Missing | "the evaluation context length [is] not stated"; context length listed as missing | Listing 1 passes `max_length=16384` to lm_eval for the perplexity tasks and Listing 2 passes `max_length=32768` for IFEval. What stays unstated is how that value maps to the perplexity window. | pp.16-17 |
| 5 | Results, Table 11 remark | "so this is a different quantization recipe from the main tables", as fact | The paper names no algorithm for the w8a8-int8 rows and does not say whether they are separate runs. The mismatch with Table 3 is real; its cause is an inference and is now marked as one. | p.15, with p.7 |
| 6 | Results, Table 11, Method column | Row labels "+FAQ (self-generated)" and "+FAQ-8B (self-generated)" inside the transcribed table | The printed labels are +FAQ and +FAQ-8B. Self-generation is stated in the text and in the caption. Now flagged as annotation. | pp.13, 15 |
| 7 | Checks, 28.5% | "The only aggregation I found that lands near it" is the per-configuration mean (28.4%) | The paper defines no calculation. A second aggregation of Table 2 lands as near: the mean over the 12 tasks of the AVG-row reductions, 28.3%. | p.6 |
| 8 | Ablations, item 6 | "the vertical axis has no label" | The embedded Fig. 4 images are cropped at the right edge. A vertical-axis label exists and is cut off; a few pixels of it show in the (c) panels. It cannot be read. | p.16 |
| 9 | Limitations, Evidence, second bullet | Quantized-above-BF16 gaps "cannot be real gains from quantization" | The paper reports no variance, so nothing in it rules such gains in or out. Softened to implausible. | pp.6, 12 |
| 10 | Limitations, Evidence, third bullet | "The paper does not discuss this" | It does not discuss the INT4-above-INT8 inversions. It does call these benchmarks highly sensitive to precision loss, and it cites the high variance of reasoning tasks as its reason for 32 to 64 AIME runs. | pp.7, 12 |
| 11 | Limitations, Evidence, last bullet | "The 28.5% and 22% headline figures are not reproducible from the tables" | This contradicted the note's own Checks: 28.5% is matched to within 0.2 by two means of ratios over Table 2. Only 22% has no derivation from Table 3. | pp.6-7 |
| 12 | Limitations, Claims, Sec. 5.2.1 | The sentence on the AVG perplexity read per benchmark only, and judged false | Per benchmark it fails (LAMBADA 6.86 to 6.91). Read as one mean over the three benchmarks, the AVG rows fall, 20.40 to 19.71. The second reading is now given, with its own exception (AWQ INT4). | p.5 (Table 1), p.6 |
| 13 | Limitations, Claims, GPTQ INT4 dip | "the drop is largely regression from a lucky baseline, not evidence for the paper's hypothesis" | The MGSM baseline (56.4) is above BF16 (54.6), which fits regression to the mean, but with no variance reported neither reading can be established. Softened. | p.6 |
| 14 | Limitations, Unmatched comparison | "Evaluation runs with the chat template and thinking enabled (Listings 2-3, p.17)" | Listing 2 (IFEval) applies the chat template and does not set thinking. Listing 3 (specialized tasks) applies the template with thinking enabled. Listing 1 sends perplexity to the plain completions endpoint. Within lm_eval only IFEval and MGSM are generative; the rest are log-likelihood evaluations. | pp.13, 16-17 |
| 15 | Relation to other work, BF16Tradeoffs | "Both support reading FAQ's gains as instruction-style or CoT-style data against generic text" | The seed set is unnamed. The paper calls the baseline data generic, but Fig. 1 shows a question-answer sample. The inference holds only if the baseline is generic text, and is now stated with that condition. | pp.1, 3 |
| 16 | Relation to other work, SpQR | "most likely a configuration issue" | No SpQR setting other than group_size 128 is given, so the cause cannot be told. Softened to a suggestion; Table 5 added as a second instance of the same pattern. | pp.5, 8, 11 |
| 17 | Relation to other work, What FAQ adds | The INT8 drops are shown "without comment" | The paper remarks in general terms that these benchmarks are sensitive to precision loss. It says nothing about INT8 in particular. | p.7 |

### Added

1. Fig. 3 marker positions (12 markers) set against the cell means of Tables 2-3, with the SPQR mismatch between figure and table.
2. The Fig. 2 activation thumbnails are the Fig. 4(a) pair again; nine distinct activation images in the whole paper; re-run of the panel comparison.
3. Fig. 5(b) against Table 11: self-regenerated data are not visibly smoother than seed data, yet are credited with a gain.
4. Cell tallies for the appendix tables: Table 6 (39 higher, 33 lower), Table 7 (24, 6), Table 8 (24, 3 tied, 9), Table 9 (10, 1 tied, 4), Table 10 (18, 18); the decomposition of Table 10's +0.19; IFEval higher in 11 of 12 FAQ-versus-seed pairs.
5. lm_eval modes per task and the vLLM-only constraint for IFEval (A.3.1, p.13); the `max_length` settings and task names in Listings 1-2; no LAMBADA command is shown.
6. The split of the tallies between the two generative lm_eval tasks and the ten log-likelihood tasks (Tables 2, 8, 10).
7. Two claims from the contribution list (first-work novelty; family priors over architectural similarity) and the stated aim of closing the gap to QAT, with no QAT result in the paper.
8. "Up to 28.5%" is not a maximum in the paper's own tables (50%, 71%, 46.7%).
9. More attempts at 22%: 15.8%, 18.3%, 15.2%, 18.7%; the nearest value in the paper is 21.4% for Qwen3-30B-A3B.
10. Two further claims the tables do not carry: consistent per-benchmark gains and the INT4 emphasis (Sec. 5.2.3 and the Table 3 caption); consistent improvement on Llama3.1-8B-Instruct (A.4.1).
11. Two further slips: the SPQR markers of Fig. 3; BRECQ listed twice in the references.
12. Mechanism: the core hypothesis of p.7 against the MGSM explanation of p.6; the family premise of activation agreement is asserted (p.2, p.4) and never measured.
13. The paper's own descriptions of the baseline calibration set (human-provided, generic, standard and pre-existing, real-world), which is all it says about it.
14. The reference list prints the GPTQ paper under the title OPTQ (p.9).
15. The distilled model's full-precision LAMBADA numbers (perplexity 27.32 against 6.19; accuracy 36.89 against 61.6), under open question 11.
16. Reproducibility: two more items given, two more missing.
17. The wording on repeats (p.12) points to repeated evaluation of one quantized model.

### Not verified

- The five [FROM MEMORY] items: AIME has 30 problems per year; the lm_eval `wikitext` task reports word perplexity; model-generated text has lower perplexity than human text; the ACL-style layout; OPTQ as the proceedings title of GPTQ. None is in the PDF and no web source was consulted. None contradicts the paper. The first is at least consistent with it: the BF16 AIME cells of Table 3 (83.3, 76.7) are 25/30 and 23/30.
- How the paper computed its two headline percentages. For 28.5% two aggregations of Table 2 land within 0.2 and cannot be told apart from the printed digits. For 22% no aggregation of Table 3 was found.
- Which of Fig. 3 and Table 3 carries the correct SPQR math/code values. The text sides with the table.
- Points the paper leaves open, so that the note's readings stay inferences: the seed calibration set; the generator for Qwen3-30B-A3B; the algorithm behind w8a8-int8 and why its Qwen3-8B rows differ from Table 3; whether quantization or only evaluation was repeated; the layers shown in Fig. 4(b)-(d); what the `out_features` axis indexes; the text of the cut-off vertical-axis label.
- Figure readings. Fig. 3 positions come from pixel coordinates, not printed numbers; ten of the twelve are reproduced by the tables, which validates the linear map. The warm-pixel share used for Fig. 5 is a rough proxy and supports only the ordering of the three panels.
- Statements about other papers. They were compared with this project's notes (GPTQv2, GPTQ, AWQ, SpQR, CalibrationOutliers, ZipCal, TaskStratifiedScaling, FragCal, BF16Tradeoffs, LLM-QAT-verified, QuantizationSurvey, PrefixQuant, IntactKV, KVSink, FPTQ-verified), and every quoted figure matches those notes. The other PDFs were not opened.

### Ledger

`ptq/research_notes/ledger/FAQ.csv` was present, well formed (eight columns, as in `AWQ.csv`) and in agreement with the read coverage: 17 pages, all read, appendix A.1-A.4 with Figures 4-5 and Listings 1-5. Two fields were updated to record the verification pass and the fact that the Fig. 3 positions, though not printed, have now been read.
