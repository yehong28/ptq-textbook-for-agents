# TesseraQ: Ultra Low-Bit LLM Post-Training Quantization with Block Reconstruction

[Primary paper, 2410.19103v1](https://arxiv.org/html/2410.19103v1). §§3–4 in HTML, Algorithm 1, Tables 1 and 3–8, plus the authors’ implementation.

## A reproduction trap

[§3.2, Eq. 6 and Algorithm 1](https://arxiv.org/html/2410.19103v1#S3) rank each fractional decision by its distance from 0.5 and describe freezing the **lowest** scores first. In the [authors’ implementation, lines 372–378](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/tesseraq.py#L372-L378), decisions further from 0.5 than a quantile threshold freeze. That selects the **highest** scores. Which rule produced the paper’s numbers remains uncertain.

The remaining soft decisions and dequantization scales optimize block reconstruction. §4.1 uses Adam at 0.001 with 20 rounds of 250 steps. The 512 × 2,048 calibration positions represent a corpus reused during optimization.

## Evidence to reproduce first

- Table 6, Llama-2-7B W2A16 g128 WikiText2 perplexity, lower is better. AWQ scores 14.65, progressive rounding alone 7.72, scale tuning alone 8.58 and both 6.82.
- [Table 5](https://arxiv.org/html/2410.19103v1#S4) gives 3.2 h and 17.5 GB for 128 samples with batch 1 versus 6.0 h and 65.4 GB for 512 with batch 4. Accelerator model is unresolved for these rows. Table 8 measures inference.
- At 512 samples and batch 4, switching calibration from WikiText2 to C4 raises WikiText2 perplexity from 6.82 to 8.05 but improves five-task accuracy from 58.35% to 59.27%.

## Check the ordering on five entries

The [example schedule](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/README.md#L212-L224) starts at quantile 0.8. The [optimization loop](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/tesseraq.py#L196-L246) applies the mask before gradient updates and logs the intended hard fraction as one minus the quantile. [The rectified sigmoid](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/module_utils.py#L23-L36) maps infinite logits to exactly 0 and 1. The [forward path](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/tesseraq.py#L441-L447) uses its outputs as rounding values. Freezing therefore means saturating the selected entries while the others can still move. The [final pass](https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ/blob/0013b479a71a0ce0a27fc1692f903062554ba805/llmc/compression/quantization/tesseraq.py#L250-L257) hardens the remaining entries.

For soft outputs 0.05, 0.30, 0.49, 0.62 and 0.85, the distances are 0.45, 0.20, 0.01, 0.12 and 0.35. Their interpolated 80th percentile is 0.37. A strict greater-than test freezes 0.05. The paper’s lowest 20% freezes 0.49. A tie at the cutoff can change the selected count. This is a static test of the rules at commit `0013b479`. The saved review summary (workspace file `ptq/rejected_papers/01-quick-review-summaries-batch2.md`) already records concerns about §3.2, but the ordering example here is an independent observation.

## Proposed check

With one AWQ initialization, compare both hardening orders and a random control. Hold the fraction frozen at each step constant, including ties. Log the fraction that actually freezes per layer and the held-out block error immediately after freezing. If the final accuracies agree across multiple seeds, the specification discrepancy may matter mostly for optimization stability.

**Remaining checks** — Table 2 body, appendix tables, rendered plots, original experiment commit and execution logs.
