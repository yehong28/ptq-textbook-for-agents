# Task sensitivity

## What Makes Quantization for Large Language Models Hard? An Empirical Study from the Lens of Perturbation

Source note: `ptq/papers/PerturbationStudy.md` (Gong et al., AAAI 2024, arXiv:2403.06408).

**Idea.** The paper treats zero-shot round-to-nearest uniform quantization as an additive perturbation on weights and activations, then swaps the real quantization error for artificial perturbations of matched norm (Gaussian, uniform, Rademacher, magnitude-proportional, inverse-magnitude, and clipping) to see which property of the error matters. The reported answer is that distribution shape barely matters, error that grows with value magnitude is tolerated best, error concentrated on small values is destructive, and clipping is very harmful even when under 0.1% of values are touched (Figure 5 caption, p.5). As a check, the authors propose a calibration-free cube-root companding quantizer, which yields magnitude-increasing error.

**Concrete result.** Table 1 (p.6) shows that the damage depends strongly on which task is measured and on model family. For OPT-66B at W4A16, uniform quantization moves Wikitext-2 perplexity only from 7.14 to 8.65, yet Lambada accuracy falls from 83.01 to 41.01; the non-uniform quantizer restores Lambada to 81.63. Under W8A8, uniform quantization collapses OPT-13B and larger (Wikitext-2 perplexity in the thousands, Lambada 5.38 or lower) while BLOOM degrades mildly. On LLaMA-7B W4A16 (Table 2, p.6) the data-free method reaches 20.92 / 8.23 on Wikitext-2 / C4, close to GPTQ (21.09 / 8.48) but behind AWQ (20.77 / 8.03).

**Coverage gaps in the note.** The perturbation evidence (Figures 1, 4, 5) was read from captions and text only, so no bar values are available. Table 3 (4-shot MMLU) has an unstated bit setting and an average column inconsistent with its categories; I do not cite it. Perplexity uses only the first 2000 samples. No 2-bit or 3-bit results exist.

**My take (labeled opinion).** For task sensitivity, the useful lesson is that perplexity can understate damage: a model whose perplexity looks nearly intact can lose half its Lambada accuracy. The "avoid clipping" conclusion seems overstated, since the experiment never credits the finer step size that clipping buys, which is the trade-off calibration-based clip search exploits. The companding result is a helpful data-free baseline, but it is untested below 4 bits and adds inference cost.

## Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models

Source note: `ptq/papers/TaskStratifiedScaling.md` (Zhou et al., arXiv:2508.18609v4; no venue printed).

**Idea.** This is an empirical regression study on GPTQ, with no new quantization algorithm. Earlier quantized-LLM scaling laws use only model size and bit-width and predict aggregate performance. The authors add two GPTQ hyperparameters, group size G and calibration set size Cb, and fit a separate law for each of three capability tiers: knowledge memorization (KM), application (KA), and reasoning (KR). The law is a multiplicative power form in N, log2 B, log2 Cb and G for the negative log of baseline-adjusted accuracy, fitted by OLS on Qwen3 models from 0.6B to 14B across 14 benchmarks, then refit on Llama-3.

**Concrete result.** Table 2 (p.7) gives the bit-width exponent per tier on Qwen3: KR -1.356, against KM -0.964 and KA -0.982, so reasoning degrades fastest as bits fall. Adding G lifts the general fit from adjusted R2 0.9125 to 0.9466, while Cb adds under 0.001 (Table 1, p.7). At 2 bits (Sec. 4.3.2, pp.7-8) models under 2B collapse on everything; at 4B and above, KM and KA still fit (adjusted R2 about 0.91 and 0.87) but KR is flat at about 0.22, meaning reasoning collapses whatever G and Cb are.

**Coverage gaps in the note.** Figures were read from captions and prose only. No raw per-configuration accuracies are tabulated. The 2-bit exponents appear only as approximate prose values with no standard errors.

**My take (labeled opinion).** The tier ordering is the paper's most useful contribution, but it is weaker than the headline suggests. On Llama-3 the KR gap nearly vanishes (-1.645 versus -1.596 and -1.462, Table 3, p.8) with overlapping intervals, so "reasoning is most bit-sensitive" is established for one family. The calibration-size exponent is significant only for KM, and barely (Table 7, p.15), so claims about calibration sensitivity by task rest on thin evidence. I also distrust the pooled law at low bits: the authors' own 3-bit and 2-bit refits show the G and Cb exponents shifting severalfold, which signals missing interaction terms. I would cite the 2-bit reasoning collapse as a qualitative finding only.

## The Uneven Impact of Post-Training Quantization in Machine Translation

Source note: `ptq/papers/TranslationEvaluation.md` (Marie and Fujita, arXiv:2508.20893v1; no venue printed).

**Idea.** This is an evaluation paper with no new method. It asks how weight-only quantization affects machine translation across languages, model sizes and toolchains. Five models from 1.7B to 70B (Qwen3 and Llama 3.x) are quantized with AWQ, bitsandbytes NF4, GGUF K-quants with an importance matrix, and AutoRound at 4 bits, and with GGUF and AutoRound at 2 bits. Translations over 55 WMT24++ languages in both directions are scored with COMET; six languages spanning high to low resource are reported. Side studies vary decoding temperature and the language of the calibration set.

**Concrete result.** The loss is uneven by language. For Qwen3-8B with GGUF Q2_K, English to Japanese falls 85.7 to 83.7 and French 80.8 to 79.2, while Bengali falls 76.1 to 59.9 and Malayalam 57.9 to 40.6 (Table 3, p.7). At 4 bits the two largest models rarely lose more than a point, but Llama-3.1-8B with bitsandbytes loses 7.7 on Bengali to English against 0.3 on French (Table 2, p.6).
**Coverage gaps in the note.** Tables were read from extracted text, not the rendered PDF. There are no 3-bit results. Every configuration is a single run with no confidence intervals, and only six of 55 languages appear in the paper.

**My take (labeled opinion).** The central finding, that quantization damage concentrates on languages the model already handles poorly, looks robust and matters for task sensitivity: an English-only check would miss it. I am less convinced by two secondary claims. The method ranking at 2 bits is not an equal-budget comparison, since the note flags (from memory) that GGUF Q2_K is mixed precision, and the paper reports no bits per weight. The calibration-language benefit rests on one cell (English to Bengali, 44.9 to 48.0, Table 7, p.9), and the paper's text misreads its own Table 8, where Bengali calibration is 0.8 worse into English. The note also spots Llama-3.1-8B translating Bengali to English better at 2 bits than 4 (70.2 versus 68.0), which suggests a failure mode, not graded degradation.