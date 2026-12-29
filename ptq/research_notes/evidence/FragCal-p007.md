# FragCal · Figure 2, task-group recovery

Page 7 image (workspace file `ptq/inbox/figure-queue/FragCal-p007.png`) · [Source PDF](https://arxiv.org/pdf/2611.11079v1#page=7) · [arXiv 2611.11079v1](https://arxiv.org/abs/2611.11079v1) · [Original notes](../../papers/FragCal.md)

**All three brackets are in the iterative group.** They divide blue by red. The y-axis is the percentage of the FP-to-Pile accuracy gap recovered by FragCal. Blue covers MMLU, ARC-Challenge and HellaSwag, red the seven remaining tasks, green all ten. The x-axis groups methods by operating width.

| Method | Weight format | Target / other, printed | Target and other gap closure, visual estimates |
|---|---|---|---|
| OmniQuant | W2 | 1.9× | ≈12% and ≈6% |
| SignRound V2 | W2 | 5.6× | ≈30% and ≈5% |
| AQLM | W2-equivalent codebook | 1.2× | ≈21% and ≈18% |

The W3 single-pass methods RTN-opt, AWQ and GPTQ have no printed ratios. The plot aggregates models. The primary panel in §3 includes Qwen3-1.7B and 8B, Llama-2-7B, Mistral-7B-v0.1, Qwen2.5-7B-Instruct and Phi-3-mini-4k-instruct. The main OmniQuant summary excludes Mistral. Figure 2 gives no per-model breakdown.

**Limit on interpretation.** The red group includes ARC-Easy and OpenBookQA, whose training data also enter calibration. The figure uses Pile-128 for SignRound V2. Table 6 instead uses the five-model Pile-200 comparison in accuracy percentage points, with a stricter five-task control. Its paired difference of +3.65 pp cannot be read as the plotted ratio. This resolves the unmatched brackets in the original extraction notes.
