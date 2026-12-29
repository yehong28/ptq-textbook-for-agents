# ResQ · Figure 6b, calibration sample count

Page 8 image (workspace file `ptq/inbox/figure-queue/ResQ-p008.png`) · [Source PDF](https://arxiv.org/pdf/2412.14363v2#page=8) · [arXiv 2412.14363v2](https://arxiv.org/abs/2412.14363v2) · [Original notes](../../papers/ResQ.md)

**The 128-sample plateau applies to the 8B curve only.** The x-axis counts WikiText calibration samples used to fit projections. The y-axis is average MMLU accuracy as a fraction, higher is better. Marker positions on the linear x-axis imply the six counts below. The paragraph “Calibration dataset” in §5.4 explicitly mentions 128 and 512. All accuracies are visual estimates, approximately ±0.002.

| Samples | Meta-Llama-3-8B, purple solid diamonds | Llama-3.2-3B, red dashed circles |
|---|---|---|
| 16 | 0.563 | 0.488 |
| 32 | 0.569 | 0.476 |
| 64 | 0.569 | 0.478 |
| 128 | 0.574 | 0.495 |
| 256 | 0.574 | 0.474 |
| 512 | 0.572 | 0.498 |

The 8B curve gains at 32 and 128, stays flat at 256 and edges down at 512. The 3B curve improves from 32 through 128 and from 256 to 512. Its highest point at 512 is only about 0.3 percentage points above 128. The plot contains no error bars or repeated-calibration statistics to establish a reliable advantage.

ResQ’s headline configuration in §6 uses INT8 for a one-eighth high-variance subspace and INT4 for the remainder of weights, activations and KV cache. Panel (b) does not identify its exact bit settings. The three W/A/KV and down-projection variants labeled in (a) apply to the rank ablation.
