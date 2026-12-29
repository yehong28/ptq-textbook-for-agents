# BiLLM · Figure 11, PTB and C4 perplexity

Page 15 image (workspace file `ptq/inbox/figure-queue/BiLLM-p015.png`) · [Source PDF](https://arxiv.org/pdf/2402.04291v2#page=15) · [arXiv 2402.04291v2](https://arxiv.org/abs/2402.04291v2) · [Original notes](../../papers/BiLLM.md)

**All 54 labels are printed above bars.** PTB appears on the left and C4 on the right in each panel. The dark, gray and red bars within each group are GPTQ (2 bits), PB-LLM (1.7 bits) and BiLLM (1.1 bits), respectively. Appendix D on p. 14 identifies the metric as perplexity, lower is better. Vertical scales differ across the panels.

| Model | PTB GPTQ | PTB PB-LLM | PTB BiLLM | C4 GPTQ | C4 PB-LLM | C4 BiLLM |
|---|---|---|---|---|---|---|
| LLaMA-13B | 196.7 | 213.17 | 85.32 | 21.2 | 39.51 | 16.93 |
| LLaMA-2-13B | 470.34 | 719.25 | 332.09 | 29.47 | 144.59 | 27.54 |
| OPT-13B | 27.16 | 110.47 | 26.98 | 18.83 | 53.26 | 19.89 |
| OPT-1.3B | 163.72 | 278.52 | 103.82 | 69.07 | 180.05 | 66.51 |
| OPT-2.7B | 87.22 | 143.93 | 76.99 | 57.75 | 96.13 | 45.82 |
| OPT-30B | 20.86 | 35.05 | 21.24 | 15.13 | 25.29 | 16.15 |
| LLaMA-30B | 83.23 | 141.09 | 47.54 | 15.38 | 35.85 | 12.26 |
| LLaMA-65B | 63.9 | 66.8 | 46.99 | 11.56 | 16.92 | 11.12 |
| OPT-66B | 109.49 | 45.24 | 18.57 | 61.01 | 34.98 | 14.13 |

**Derived ranking.** BiLLM is lowest on 8 of 9 PTB groups and 7 of 9 C4 groups. GPTQ wins OPT-13B on C4 and OPT-30B on both datasets. PB-LLM beats GPTQ on both OPT-66B datasets. GPTQ’s OPT-66B results also break a simple monotonic model-size trend. Bit budgets differ across methods and the bars show no uncertainty. Table 8 below the figure uses different models and a different metric.
