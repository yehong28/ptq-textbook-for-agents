# CommVQ · Figure 2, needle retrieval by position

Page 8 image (workspace file `ptq/inbox/figure-queue/CommVQ-p008.png`) · [Source PDF](https://arxiv.org/pdf/2506.18879v1#page=8) · [arXiv 2506.18879v1](https://arxiv.org/abs/2506.18879v1) · [Original notes](../../papers/CommVQ.md)

**The heatmap score ranges from 0 (pink) to 10 (turquoise).** The x-axis is context length in tokens, the y-axis is needle depth in percent, with 0 at the top. Rows correspond to 0, 11, 22, 33, 44, 56, 67, 78, 89 and 100%. Panel titles specify Llama-3.1-8B-Instruct. All numbers below are approximate color readings. No cell scores are printed.

| KV cache | 16K and 32K | 64K | 96K | 128K |
|---|---|---|---|---|
| FP16, top left | Near 10 throughout | About 7 at 0–56%, near 10 at 67–100% | About 6 at 0–44%, near 10 below | About 5 at 0–33%, near 10 at 44–100% |
| CommVQ-2, top right | Near 10 | Same broad split as FP16 | About 5–6 at 0–44%, near 10 at 56–100% | About 5 at 0–33%, about 9 at 44%, then near 10 |
| KIVI-1, bottom left | About 3, rising to 4–5 at 100% | About 3 at 0–56%, about 2 at 67–89%, about 3 at 100% | Around 1–2 throughout | Around 1–2 throughout |
| CommVQ-1, bottom right | Near 10 at 0–89%, about 7 at 100% | About 3–6 at 0–56%, near 10 at 67–89%, about 9 at 100% | About 5–7, even at high depth | About 4–5 at 0–33%, about 6–7 at 44–100% |

The two-bit pattern closely tracks FP16 with small local differences. The clearest extra loss for CommVQ-1 occurs at 96–128K in the high-depth rows where FP16 is nearly perfect. At 64K and several shallow depths, even KIVI-1 appears slightly ahead of CommVQ-1. The broad ordering should not be applied to every cell.

The suffixes are method names. Table 3 on this page reports average bits of 2.00 for KIVI-1 and 1.03 for CommVQ-1 on GSM8K. Figure 2 does not itemize its own storage overhead. Keep raw retrieval scores separate from exact-match percentages on that benchmark.
