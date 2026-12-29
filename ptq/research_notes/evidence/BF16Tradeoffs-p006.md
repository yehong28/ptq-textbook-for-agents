# BF16 trade-offs · Figure 1, output similarity

Page 6 image (workspace file `ptq/inbox/figure-queue/BF16Tradeoffs-p006.png`) · [Source PDF](https://arxiv.org/pdf/2411.02355v4#page=6) · [arXiv 2411.02355v4](https://arxiv.org/abs/2411.02355v4) · [Original notes](../../papers/BF16Tradeoffs.md)

**All 36 values are printed.** Figure 1 contains three heatmaps in descending order of Llama-3.1-Instruct model size. The vertical bars beside them are color scales. Yellow denotes 0 and blue 1. The columns compare greedy model outputs against the corresponding BF16 outputs on Arena-Hard-Auto-v0.1 prompts (§4.4). A larger value means greater agreement with that reference.

| Model | Row | Format | ROUGE-1 | ROUGE-L | BERTScore | STS |
|---|---|---|---|---|---|---|
| 405B | FP8 | W8A8-FP | 0.74 | 0.6 | 0.94 | 0.97 |
| 405B | INT8 | W8A8-INT | 0.68 | 0.51 | 0.92 | 0.95 |
| 405B | INT4 | W4A16-INT | 0.7 | 0.54 | 0.93 | 0.96 |
| 70B | FP8 | W8A8-FP | 0.75 | 0.63 | 0.95 | 0.97 |
| 70B | INT8 | W8A8-INT | 0.7 | 0.54 | 0.93 | 0.96 |
| 70B | INT4 | W4A16-INT | 0.67 | 0.51 | 0.92 | 0.95 |
| 8B | FP8 | W8A8-FP | 0.66 | 0.51 | 0.93 | 0.96 |
| 8B | INT8 | W8A8-INT | 0.63 | 0.47 | 0.92 | 0.95 |
| 8B | INT4 | W4A16-INT | 0.58 | 0.41 | 0.9 | 0.94 |

FP8 is closest to BF16 in all 12 model-by-metric comparisons. On 405B, INT4 beats INT8 on all four metrics. The ranking reverses at 70B and 8B. These comparisons change activation precision as well as weight precision. No uncertainty intervals are shown. The plot measures similarity to a particular decoded response, so it cannot establish downstream accuracy or latency.
