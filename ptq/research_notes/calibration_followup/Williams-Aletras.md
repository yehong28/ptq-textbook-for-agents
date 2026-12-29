# How much does the choice of calibration corpus move accuracy?

[Williams and Aletras, arXiv 2311.09755v2](https://arxiv.org/pdf/2311.09755v2). I read the experimental setup, results on the first two tables, and the quantization settings in Appendix A. The [data extract](williams.csv) includes all 90 quantization rows after reshaping. The pruning rows are excluded.

## What the randomization identifies

[Sections 3.1–3.6, pp. 3–4](https://arxiv.org/pdf/2311.09755v2#page=3) compare five corpora on nine model checkpoints. Each corpus contributes ten disjoint sets sampled without replacement. One set has 128 examples of 2,048 tokens, totaling **262,144 tokens**. C4 and RefinedWeb use their first shard, and RedPajama uses the billion-token extract. CNN/Daily Mail and English Wikipedia complete the panel. The paper tests ten zero-shot tasks and WikiText perplexity. This gives 900 quantized checkpoints from 2 quantizers × 9 models × 5 sources × 10 draws in the main design. The cited 1,800 compressed models include two pruning methods.

[Table 3, p. 12](https://arxiv.org/pdf/2311.09755v2#page=12) specifies W4 GPTQ, symmetric groups of 128, damping 0.01, descending activation order and true sequential processing. SpQR uses 4-bit weights, groups of 16, 3-bit scales and offsets, and an outlier threshold of 0.2. Their stored model sizes and reconstruction procedures differ.

The stated disjointness is at the level of sampled examples. I could not determine whether documents were sampled before windows, whether the source stream was packed across documents, or whether two windows from a common document were eligible. The [linked repository’s main commit](https://github.com/mlsw/llm-compression-calibration/commit/5be77627b49c6f9134172d499b14101548467d56) available in this check added a one-line README. The [reference GPTQ loader](PV-Tuning.md) illustrates two possibilities, neither of which establishes this paper’s implementation.

## Three different measures of sensitivity

For each quantizer and model I took the maximum minus minimum of the five **source means** in [Table 1, p. 6](https://arxiv.org/pdf/2311.09755v2#page=6). I then compared the sources attaining highest mean accuracy with those attaining lowest mean WikiText perplexity in [Table 2, p. 7](https://arxiv.org/pdf/2311.09755v2#page=7). All ties at printed precision are retained.

| Quantizer | Median spread across source means | Range across nine models | Models with a source jointly best on both metrics | Largest cost of choosing the perplexity leader¹ |
|---|---:|---:|---:|---:|
| GPTQ | 0.2 pp | 0.1–0.5 pp | 2/9 | 0.3 pp |
| SpQR | 0.1 pp | 0.0–0.4 pp | 8/9 | 0.1 pp |

¹ Calculated as highest accuracy across all sources minus highest accuracy among the perplexity minimizers. This gives a tied perplexity leader the benefit of the doubt. “pp” denotes percentage points. The counts are descriptive because ties and small spans are sensitive to rounding. The source tables report standard deviations across ten calibration draws in subscript.

- **Between sources.** Vicuna-7B GPTQ ranges from 62.7% with CNN/Daily Mail to 63.2% with RedPajama. Each source’s standard deviation is 0.3 or 0.2 points respectively. Vicuna-33B GPTQ has a different tension. Wikipedia gives the lowest perplexity, 5.41, and 68.1% accuracy. Three sources reach 68.4%.
- **Across individual sets.** The [p. 6 analysis of Figure 4](https://arxiv.org/pdf/2311.09755v2#page=6) reports 0.9–1.6 points for GPTQ and 0.6–1.0 for SpQR across all 50 draws. Taking a range over individual draws mixes sampling and corpus effects and selects extreme values.
- **Across sample counts.** The same page reports LLaMA-7B GPTQ WikiText perplexity of 6.13 ± 0.05 at one C4 example and 5.90 ± 0.03 at 128. The C4 entry of Table 2 prints 5.90 ± 0.02. The reported means coincide, but the dispersion differs. Preserve each source’s own error bar pending a check of the underlying runs.

## A follow-up that would resolve the ambiguity

Repeat the five-source comparison with both document sampling and token-weighted sampling. Keep sequence length, token budget, checkpoint, quantization options and evaluation prompts fixed. Draw independent source sets within each sampling rule. Pair seeds between rules by reusing the initial document pool, keep document IDs and token offsets, and estimate two quantities separately. One is the mean effect of changing the source. The other is variation among draws from one source.

For an analysis against [FragCal](../../papers/FragCal.md), match the model’s base or instruction status and the GPTQ activation-order setting before attributing a different effect to bit width. A search over general corpora and an intervention chosen for a particular task family ask different questions.

[Combined comparison and controls](README.md) · [Local arithmetic checks](validate.py)
