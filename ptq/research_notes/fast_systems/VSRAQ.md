# VSRAQ · Value-and-Structure Alignment for Routing-Consistent Quantization of Mixture-of-Experts Models

[arXiv:2606.05688v1](https://arxiv.org/html/2606.05688v1) · Calibration setup and §5.1 Table 5

**Reported evidence.** VSRAQ augments AutoRound using 512 reasoning samples per model, capped at 2,048 tokens for Solar-Open-100B and 1,024 for Nemotron. On Solar W4A16, adding structure to sigmoid-aware alignment raises WikiText-2 perplexity from 6.72 to 6.81. For Solar NVFP4 it lowers perplexity from 6.98 to 6.90. The common Solar full-precision value is 6.06.

**Control to run.** Hold calibration tokens and routing seeds fixed. Track expert agreement, free generation and perplexity separately for each format.

**Scope remaining.** Accelerator type, distribution shift, serving latency and uncertainty of these changes.
