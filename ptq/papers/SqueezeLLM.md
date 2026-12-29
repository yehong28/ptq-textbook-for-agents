# FILENAME MISMATCH: `SqueezeLLM.pdf` is NOT SqueezeLLM. It is the QLoRA paper.

**The file `ptq/inbox/pdf/SqueezeLLM.pdf` contains "QLoRA: Efficient Finetuning of Quantized LLMs" (arXiv:2305.14314v1).** Record this note under QLoRA. The actual SqueezeLLM paper (arXiv:2306.07629) is already in the inbox. [SqueezeLLM page-marked text](https://arxiv.org/pdf/2306.07629) · [SqueezeLLM full PDF](https://arxiv.org/pdf/2306.07629v4).

Everything below is taken from the PDF text unless marked [FROM MEMORY].

## Bibliographic data (as printed, p.1)

- Title: **QLORA: Efficient Finetuning of Quantized LLMs**
- Authors: Tim Dettmers*, Artidoro Pagnoni*, Ari Holtzman, Luke Zettlemoyer (* equal contribution)
- Affiliation: University of Washington
- Venue/date: "Preprint. Under review." arXiv:2305.14314v1 [cs.LG], 23 May 2023
- Code: github.com/artidoro/qlora, github.com/TimDettmers/bitsandbytes

## Read coverage

- 26 pages total, all 26 read from a pypdf text extraction (no page-marked .txt existed in inbox/text).
- Main text pp.1-16, references pp.17-21, appendices A-G pp.22-26: all read.
- Figures were read only through captions and whatever axis/legend text extraction produced. Figures 1, 2, 3, 4, 5, 6 are NOT numerically readable from the text; the per-bar MB numbers that Figure 6's caption says are printed on the bars did not extract.
- Tables 1-13 extracted cleanly. Equations 1, 2, 4, 5, 6 extracted with flattened sub/superscripts; reconstructed below (reconstruction flagged).

## Core problem

Finetuning large LLMs is memory-bound: 16-bit finetuning of LLaMA 65B needs ">780 GB" GPU memory (p.1). Existing quantization methods work for inference only and "break down during training" (p.1). QLoRA: freeze a 4-bit quantized base model, backpropagate through it into LoRA adapters. Claimed result: 65B finetuned on one 48 GB GPU, 33B on one 24 GB GPU, with no loss vs 16-bit finetuning (pp.1-2).

Relevance to a PTQ survey: this is not a calibration-based PTQ paper. The quantizer (NF4) is data-free, weight-only, round-to-nearest onto a fixed non-uniform codebook. Its PTQ-relevant content is (a) the NF4 data type, (b) double quantization of scale constants, (c) the claim that adapter finetuning recovers quantization loss.

## Mathematics

### Block-wise absmax quantization (Eq. 1-2, p.3)

$$X^{\text{Int8}} = \mathrm{round}\!\left(\frac{127}{\mathrm{absmax}(X^{\text{FP32}})} X^{\text{FP32}}\right) = \mathrm{round}(c^{\text{FP32}} \cdot X^{\text{FP32}})$$

$$\mathrm{dequant}(c^{\text{FP32}}, X^{\text{Int8}}) = \frac{X^{\text{Int8}}}{c^{\text{FP32}}}$$

(the paper writes "$= X^{\text{FP32}}$", ignoring rounding error). Outliers waste bins, so the tensor $X \in \mathbb{R}^{b\times h}$ is flattened and cut into $n = (b\times h)/B$ contiguous blocks of size $B$, each with its own constant $c_i$ (p.3). Note: blocks are contiguous chunks of the flattened tensor, not per-channel/per-row groups.

### LoRA (Eq. 3, p.3)

$$Y = XW + sXL_1L_2,\quad L_1\in\mathbb{R}^{h\times r},\ L_2\in\mathbb{R}^{r\times o}$$

### NormalFloat (Eq. 4, pp.4-5)

Starting point: quantile quantization (equal mass per bin), described as information-theoretically optimal. Empirical quantile estimation is expensive and approximate (SRAM quantiles), with large error on outliers. If weights are $\mathcal N(0,\sigma^2)$, all tensors share the same quantiles up to scale, so the codebook can be precomputed once:

1. Estimate the $2^k+1$ quantiles of $\mathcal N(0,1)$.
2. Normalize the resulting values into $[-1,1]$.
3. Normalize the weight tensor (block) into $[-1,1]$ by absmax rescaling, then round to nearest codebook entry.

Codebook values (reconstructed from flattened extraction; the "2k + 1" in the text is $2^k+1$):

$$q_i = \frac12\left(Q_X\!\left(\frac{i}{2^k+1}\right) + Q_X\!\left(\frac{i+1}{2^k+1}\right)\right)$$

$Q_X$ = quantile function of $\mathcal N(0,1)$. Derivation step: $q_i$ is the midpoint of two adjacent quantile boundaries, so each bin has (approximately) equal probability mass $1/(2^k+1)$.

Exact zero: a symmetric $k$-bit code has no exact 0. Fix (p.5): build quantiles for two half-ranges, $2^{k-1}$ values for the negative part and $2^{k-1}+1$ for the positive part, union them and drop the duplicated zero, giving $2^k$ values including exact 0. The result is asymmetric.

NF4 codebook (Appendix E, p.24):
`[-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]`
(7 negative levels + 0 + 8 positive levels.)

Unstated tension: the paper says step 3 (absmax scaling) "is equivalent to rescaling the standard deviation of the weight tensor to match the standard deviation of the k-bit data type" (p.4). That holds only if absmax/sigma is constant across blocks; absmax of a 64-element block is itself a noisy statistic. The paper does not address this.

### Double Quantization (p.5)

With FP32 constants and block size 64, overhead is $32/64 = 0.5$ bits/param. Quantize the first-level constants $c_2^{\text{FP32}}$ to FP8 with block size 256, after subtracting their mean (they are all positive, so centering enables symmetric quantization):

$$\frac{8}{64} + \frac{32}{64\cdot 256} = 0.127\ \text{bits/param},\qquad \text{saving } 0.373\ \text{bits/param}$$

(about 3 GB for a 65B model, p.2). Effective storage is therefore about 4.127 bits/weight, not 4.

### QLoRA layer (Eq. 5-6, p.5)

$$Y^{\text{BF16}} = X^{\text{BF16}}\,\mathrm{doubleDequant}(c_1^{\text{FP32}}, c_2^{k\text{-bit}}, W^{\text{NF4}}) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

$$\mathrm{doubleDequant}(c_1^{\text{FP32}}, c_2^{k\text{-bit}}, W^{k\text{-bit}}) = \mathrm{dequant}(\mathrm{dequant}(c_1^{\text{FP32}}, c_2^{k\text{-bit}}), W^{4\text{bit}}) = W^{\text{BF16}}$$

Gradients are computed only for $L_i$; the base weights are dequantized to BF16 for forward and backward passes. NF4 for $W$ (block 64), FP8 for $c_2$ (block 256).

## Algorithm (pseudocode, assembled from pp.4-5)

```
# offline, once
codebook = NF4 values (Appendix E)

# quantize base model (data-free)
for each linear weight W:
    flatten W; split into blocks of 64
    for each block b:
        c2[b] = absmax(b)
        idx[b] = nearest_codebook_index(b / c2[b])       # 4 bits each
    c2 = c2 - mean(c2)
    split c2 into blocks of 256
    for each block g: c1[g] = FP32 scale; c2q[g] = FP8 quantize(c2[g])
    store idx, c2q, c1

# finetune
attach LoRA (L1, L2) to ALL linear layers of every transformer block
for each batch:
    W_bf16 = doubleDequant(c1, c2q, idx)     # on the fly
    Y = X @ W_bf16 + X @ L1 @ L2
    backprop; update only L1, L2
    optimizer state in NVIDIA unified (paged) memory; gradient checkpointing on
```

## Empirical numbers

### Data type comparison (pure post-quantization, no finetuning)

- Table 2 (p.7), Pile Common Crawl mean perplexity over 125M-13B OPT, BLOOM, LLaMA, Pythia: Int4 34.34; Float4 (E2M1) 31.07; Float4 (E3M0) 29.48; NFloat4 + DQ 27.41. No 16-bit baseline row is given in this table.
- Figure 3 (p.6): mean zero-shot accuracy (Winogrande, HellaSwag, PiQA, Arc-Easy, Arc-Challenge) vs total model bits for 4-bit LLaMA with Float, NFloat, NFloat+DQ. Caption: NF "significantly improves" bit-for-bit accuracy over 4-bit Float; DQ gives "only minor gains". Values are plot-only; not extractable.

### QLoRA vs 16-bit finetuning

- Table 3 (p.7), GLUE acc. (RoBERTa-large) and Super-NaturalInstructions RougeL (T5-80M / 250M / 780M / 3B / 11B):
  - BF16: 88.6 | 40.1 / 42.1 / 48.0 / 54.3 / 62.0
  - BF16 replication: 88.6 | 40.0 / 42.2 / 47.3 / 54.9 / -
  - LoRA BF16: 88.8 | 40.5 / 42.6 / 47.1 / 55.4 / 60.7
  - QLoRA Int8: 88.8 | 40.4 / 42.9 / 45.4 / 56.5 / 60.7
  - QLoRA FP4: 88.6 | 40.3 / 42.4 / 47.5 / 55.6 / 60.9
  - QLoRA NF4 + DQ: - | 40.4 / 42.7 / 47.7 / 55.3 / 60.9
  - Note: at T5-11B all adapter rows (60.7-60.9) are below the BF16 full-finetune figure 62.0, which is not replicated. The text claims replication only for "125M to 3B" (p.7).
- Table 4 (p.8), mean 5-shot MMLU, LLaMA finetuned on Alpaca / FLAN v2:
  - BFloat16: 7B 38.4 / 45.6; 13B 47.2 / 50.6; 33B 57.7 / 60.5; 65B 61.8 / 62.5; mean 53.0
  - Float4: 37.2 / 44.0; 47.3 / 50.0; 55.9 / 58.5; 61.3 / 63.3; mean 52.2
  - NFloat4 + DQ: 39.0 / 44.5; 47.5 / 50.7; 57.3 / 59.2; 61.8 / 63.9; mean 53.1
  - The mean hides per-cell gaps: NF4+DQ is 1.1 below BF16 at 7B FLAN v2 and 1.3 below at 33B FLAN v2, and 1.4 above at 65B FLAN v2. No seeds or confidence intervals are reported for this table.
- Figure 2 (p.6): RougeL of LLaMA 7B on Alpaca for QLoRA-All / QLoRA-FFN / QLoRA-Attention vs Alpaca (ours) and Stanford-Alpaca 16-bit baselines. Text: LoRA on all linear transformer-block layers is required to match full finetuning; rank r does not matter. Values plot-only.
- Table 5 (p.8), MMLU 5-shot, QLoRA-finetuned LLaMA 7B / 13B / 33B / 65B: no tuning 35.1 / 46.9 / 57.8 / 63.4; Self-Instruct 36.4 / 33.3 / 53.0 / 56.7; Longform 32.1 / 43.2 / 56.6 / 59.7; Chip2 34.5 / 41.6 / 53.6 / 59.8; HH-RLHF 34.9 / 44.6 / 55.8 / 60.1; Unnatural Instruct 41.9 / 48.1 / 57.3 / 61.3; Guanaco (OASST1) 36.6 / 46.4 / 57.0 / 62.2; Alpaca 38.8 / 47.8 / 57.3 / 62.5; FLAN v2 44.5 / 51.4 / 59.2 / 63.9.
  - Most finetuned 33B/65B models score below the untuned base model.

### Chatbot results (peripheral to PTQ)

- Table 1 (p.2), GPT-4-judged Elo on Vicuna benchmark: GPT-4 1348; Guanaco 65B (41 GB) 1022; Guanaco 33B (21 GB) 992; Vicuna 13B (26 GB) 974; ChatGPT 966; Guanaco 13B (10 GB) 916; Bard 902; Guanaco 7B (6 GB) 879; all +-1.
- Table 6 (p.10), Vicuna score as % of ChatGPT (mean, 95% CI): GPT-4 114.5% (2.6%); Bard 94.8% (4.1%); Guanaco 65B 99.3% (4.4%); Guanaco 33B 97.8% (4.4%); Open Assistant 33B 16-bit 94.9% (4.5%); Vicuna 13B 16-bit 94.9% (4.5%); Guanaco 13B 90.4% (5.2%); Guanaco 7B 87.0% (5.4%); FLAN v2 65B 48.4%; Alpaca 65B 70.7%.
- Table 7 (p.11), Elo (human Vicuna / GPT-4 Vicuna / GPT-4 OA): GPT-4 1176 / 1348 / 1294; Guanaco-65B 1023 / 1022 / 1008; Guanaco-33B 1009 / 992 / 1002; ChatGPT-3.5 Turbo 916 / 966 / 1015; Vicuna-13B 984 / 974 / 936; Guanaco-13B 975 / 913 / 885; Guanaco-7B 1010 / 879 / 860; Bard 909 / 902 / -.
- Agreement: system-level Kendall tau 0.43, Spearman 0.55; example-level GPT-4 vs human majority Fleiss kappa 0.25 (p.10); inter-human Fleiss kappa 0.42 (p.14).
- Table 8 (p.15), CrowS bias average: LLaMA-65B 66.6; GPT-3 67.2; OPT-175B 69.5; Guanaco-65B 43.5.

## Calibration setup and calibration sensitivity

- **There is no calibration.** NF4 is data-free: codebook fixed a priori from $\mathcal N(0,1)$ quantiles, scale from block absmax. No calibration dataset, sample count, or sequence length exists for the quantization step.
- No calibration-sensitivity evidence of any kind.
- The data-dependent step is the adapter finetuning. Its data sensitivity is large: Table 6 (p.10) spans 44.8%-87.0% at 7B depending on finetuning dataset; Table 11 (p.24) shows dataset size (50k/100k/150k) changes MMLU by 0.0-0.5 while dataset choice changes it by 1.5-8.0 (text, B.4 p.24). Table 11 means: 50000 -> 39.28, 100000 -> 39.16, 150000 -> 40.02.
- Finetuning sequence lengths (Table 9, p.23): source 384 / target 128 for most datasets; OASST1 target 512; HH-RLHF target 768; Longform source 512 / target 1024.
- Evaluation of the raw data types follows "the setup of Dettmers and Zettlemoyer [13]" (p.6); details are not restated in this paper.

## 2 / 3 / 4-bit differences

- **Only 4-bit (and 8-bit Int8 in Table 3) is evaluated. No 2-bit or 3-bit results.**
- Stated as a limitation (p.16): "we did not evaluate different bit-precisions, such as using 3-bit base models". The authors speculate that 3-bit GPTQ base + LoRA "might also yield 16-bit full finetuning performance" — a conjecture with no evidence in the paper.
- p.7: where the performance-precision trade-off lies for QLoRA tuning is explicitly left to future work.
- The NFk construction is defined for general k (p.5) but only the k=4 codebook is given.

## Cross-layer / cross-block error interaction, error propagation

- **Nothing.** No layer-wise reconstruction objective, no Hessian, no analysis of error accumulation through depth. Each block of 64 weights is quantized independently of data and of all other weights.
- The only depth-related finding is about adapters, not error: LoRA on all linear layers is needed to match 16-bit; attention-only (query/value) LoRA is not enough (Figure 2, p.6). One could read this as end-to-end compensation needing capacity in every layer, but the paper does not frame it as error propagation.
- Compensation is end-to-end through the task loss, which is the implicit alternative to layer-wise PTQ error correction.

## Compute cost

- LLaMA 65B 16-bit finetuning: >780 GB; QLoRA: <48 GB (pp.1-2).
- Guanaco 33B: under 12 hours on one 24 GB consumer GPU; 65B: 24 hours on one professional GPU (pp.1-2, p.10).
- 7B on FLAN v2, batch size 1 (p.4): LoRA input gradients 567 MB; LoRA parameters 26 MB (at 0.2% of model weights); with gradient checkpointing input gradients average 18 MB per sequence; 4-bit base model 5,048 MB.
- Figure 6 (p.26) total training footprints at batch 1, seq 512: 7B 6.9 GB; 13B 11.3 GB; 33B 24.7 GB; 65B 45.0 GB. 33B does not quite fit in 24 GB without paged optimizers.
- Paged optimizers: with batch size 16 on 65B / 48 GB, same speed as regular optimizers; no hard measurements otherwise (p.6).
- Quantization cost itself is not reported (data-free rounding, so presumably negligible; the paper does not say).
- Inference/dequantization latency is not reported.
- "More than 1,000 models" finetuned in total (p.1).
- p.16: estimate that an iPhone 12 Plus could finetune 3 million tokens per night (an estimate, not a measurement).

## Hidden assumptions and implementation tricks

- Weights are zero-mean Gaussian per tensor. Appendix F (p.25) tests this per hidden unit on LLaMA 7B with Shapiro-Wilk at 5%: 7.5% of neurons rejected, "about 2.5% more than the expected false-positive rate". The authors concede outliers or large-sample p-value inaccuracy may explain it. The distributions differ per hidden unit, yet the quantizer blocks are contiguous flattened chunks of 64, not per-unit.
- Absmax scaling means one outlier in a block of 64 compresses the other 63 values toward the dense center of the codebook; small block size is the mitigation.
- "Information-theoretically optimal" means equal-mass bins (max entropy of the code), not minimum MSE and not minimum output error. The paper does not discuss this distinction. [FROM MEMORY: a Lloyd-Max quantizer minimizes MSE for a Gaussian and differs from equal-mass binning.]
- Computation dtype is BF16; weights are dequantized on every forward pass.
- Hyperparameters (B.2, p.23): LoRA r = 64, alpha = 16, all linear layers; Adam beta2 0.999; max grad norm 0.3; LoRA dropout 0.1 up to 13B and 0.05 for 33B/65B; constant LR; group-by-length batching. Table 9: LR 2e-4 (7B, 13B), 1e-4 (33B, 65B); batch 16 -> 32 -> 64.
- A.1 (p.22) search space: dropout {0.0, 0.05, 0.1}, r {8, 16, 32, 64, 128, 256}, five layer subsets. r is unrelated to final performance when LoRA is on all layers (Figure 4).
- A.2 (p.22), T5 experiments: r = 16 (small/medium/large), r = 64 (xl/xxl), alpha = 64, no dropout.
- MMLU 5-shot dev set used for validation and hyperparameter tuning (B.2).
- Train on target only: mean MMLU 38.6 vs 37.5 for source+target (Table 10, p.24; 7B, 52,000 examples).
- 16-bit baselines were re-tuned (LR 1e-6 to 5e-5, batch 8 to 128) because defaults were undertuned (p.6).
- GPT-4 judge has a strong order effect favoring the first response; scores are averaged over both orders (p.9).

## Findings buried in appendices

- App. F: the normality claim is supported only weakly (7.5% rejection); the closing sentence of the appendix is truncated in the source ("this verifies the claim that neural network weights.").
- App. B.4: dataset suitability dominates size by up to 40x in MMLU effect; sentence ends with a dangling reference ("as discussed in .").
- App. D, Tables 12-13 (pp.25-26): averaged pairwise GPT-4 judgments are transitive, giving a complete ordering Guanaco 65B > Guanaco 33B > Vicuna > ChatGPT-3.5 Turbo > Bard > Guanaco 13B > Guanaco 7B.
- App. G / Figure 6: activation gradients, not adapters, drive memory beyond the base model.
- App. B.1: OASST1 as used is only 9,209 examples.

## Contradictions the paper itself states (with other work or internally)

- Against standard LoRA practice [28]: query+value-only LoRA cannot replicate full finetuning for large models (p.6).
- Against default Stanford Alpaca hyperparameters: undertuned (p.6, Figure 2).
- Against prior inference-quantization results [13, 18]: 4-bit inference degrades vs 16-bit, but the paper claims finetuning fully recovers it (pp.6-7).
- Against benchmark practice: MMLU and Vicuna rankings are partly orthogonal (FLAN v2 best on MMLU, worst on Vicuna; p.10); current chatbot benchmarks "not trustworthy" (abstract).
- Internal inconsistencies noticed:
  - Guanaco 7B memory: 6 GB in Table 1 (p.2) vs 5 GB in text p.2, Table 6 and Table 13.
  - Guanaco 13B GPT-4 Elo: 916 (Table 1) vs 913 (Table 7).
  - Guanaco 7B vs Alpaca 13B: "more than 20 percentage points" (p.2) vs "nearly 20" (p.9); Table 6 gives 87.0% vs 69.4%.
  - Table 8 caption says Guanaco "follows the biased pattern of the LLaMA base model"; the text (p.15) says finetuning reduces bias (43.5 vs 66.6).
  - LoRA dropout: A.1 says 0.05 is useful for 7B/13B but not larger; B.2 uses 0.1 for up to 13B and 0.05 for 33B/65B.
  - Table 7 caption has an unfinished sentence ("According to human raters they have a").

## Limitations and open questions

Stated by the authors (pp.15-16):
- Not shown that QLoRA matches full 16-bit finetuning at 33B/65B (only vs 16-bit LoRA).
- No evaluation on BigBench, RAFT, HELM.
- Limited responsible-AI evaluation.
- No other bit widths, no other adapter methods.
- Paged-optimizer slowdowns not characterized.

Reader's open questions for the survey:
- How much of the "no degradation" result is the quantizer and how much is finetuning? Float4 + LoRA is only about 1 point behind (Table 4), and Int8/FP4 rows in Table 3 are also on par, so NF4's contribution after finetuning is small; its advantage is clearest pre-finetuning (Table 2).
- No comparison against calibration-based PTQ (GPTQ is cited as [18] but never used as a baseline or as the base quantizer).
- No post-quantization, pre-finetuning accuracy for the LLaMA models in table form (only Figure 3), so the size of the loss being "recovered" is not tabulated.
- Table 4 has no variance estimates; differences of about 1 point carry the NF4-vs-FP4 claim.
- Does anything hold below 4 bits? Untested here.
