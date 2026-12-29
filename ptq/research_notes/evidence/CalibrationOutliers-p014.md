# Calibration content · Figure 18, SmoothQuant

Page 14 image (workspace file `ptq/inbox/figure-queue/CalibrationOutliers-p014.png`) · [Source PDF](https://arxiv.org/pdf/2405.20835v3#page=14) · [arXiv 2405.20835v3](https://arxiv.org/abs/2405.20835v3) · [Original notes](../../papers/CalibrationOutliers.md)

**Error-bar overlap cannot be assessed in Figure 18.** The upper-left plot and caption agree on SmoothQuant W8A8. The y-axis is WikiText2 perplexity normalized to RedPajama, lower is better. The dashed line and blue bars mark 1.0. Red denotes the nonsensical calibration set from Appendix A. The x-axis lists OPT 6.7B, Llama-1 7B, Llama-2 7B, Llama-3 8B, Mistral 7B and Command R 35B. All red bars appear close to 1 at this scale. No numerical deviations or uncertainty intervals are printed. This cannot establish equivalence.

**Likely source of the question.** Figure 19 at upper right shows average normalized ARC-Challenge and PIQA accuracy, higher is better, with the same groups and colors. The paired standard-error bars visually overlap in all six groups. The chart title names SmoothQuant while the caption names GPTQ 4-bit. Leave its method unresolved when citing the page alone. Overlap of marginal standard errors does not test a paired difference.

The same page also reverses the ARC-Challenge and PIQA labels between titles and captions in Figures 20–21 and 22–23. These labeling problems do not affect the reading of Figure 18.
