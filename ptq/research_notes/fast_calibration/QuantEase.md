# QuantEase: Optimization-based Quantization for Language Models

[arXiv:2309.01885v2](https://arxiv.org/pdf/2309.01885v2#page=13) · Calibration and evaluation pp. 11–12, Table 2, p. 13

**The coordinate-descent advantage is more consistent at three bits on BLOOM.**

The study samples 128 sequences of length 2,048 from C4 and evaluates WikiText-2. QuantEase beats GPTQ in all five three-bit BLOOM rows. For BLOOM-1.1B, 25.18 becomes 23.91, while both four-bit means are 18.90. For BLOOM-3B, the three-bit result improves from 17.50 to 17.21 and the four-bit result worsens from 14.10 to 14.18.

**Limit.** These are rounded held-out perplexities in the plain quantizer comparison. The separate outlier-aware variant requires its own rate accounting. Perplexity does not measure conversion cost.

**Comparison to run.** Compare [CDQuant](CDQuant.md) and QuantEase on identical layers and fixed scale grids. Show both equal-sweep and equal-time curves against GPTQ, with exceptions disabled first.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
