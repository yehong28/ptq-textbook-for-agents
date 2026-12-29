# SmoothQuant · Figure 7, scale-dependent rankings

Page 6 image (workspace file `ptq/inbox/figure-queue/SmoothQuant-p006.png`) · [Source PDF](https://arxiv.org/pdf/2211.10438v7#page=6) · [arXiv 2211.10438v7](https://arxiv.org/abs/2211.10438v7) · [Original notes](../../papers/SmoothQuant.md)

**The sharp change is between 2.7B and 6.7B.** The y-axis gives accuracy in percent from 30% to 75%. The x-axis labels OPT model size. The gray dashed reference jointly represents FP16 and mixed-precision LLM.int8(). Orange upward triangles denote naïve W8A8, green downward triangles ZeroQuant and red circles SmoothQuant-O3, the static INT8 variant.

| OPT size | Reference and SmoothQuant-O3 | W8A8 and ZeroQuant |
|---|---|---|
| 1.3B | Around 56–57% | Similar, ZeroQuant appears a little higher than W8A8 |
| 2.7B | Around 61% | Markers nearly coincide with the reference |
| 6.7B | Around 65% | W8A8 ≈40%, ZeroQuant ≈42–43% |
| 13B | Around 65–66% | Both near 33% |
| 30B and 66B | Around 68–70% | ZeroQuant ≈33%, W8A8 ≈32% |
| 175B | Around 71–72% | W8A8 slightly above ZeroQuant |

The plot has no point labels and does not distinguish the two gray-reference methods individually. The table above uses visual estimates. Table 4 separately prints OPT-175B four-task averages of 71.6% FP16, 71.4% LLM.int8(), 71.1% O3, 32.3% W8A8 and 31.7% ZeroQuant. Those values match the endpoint pattern. Figure 7 does not spell out its averaging set. Table 3’s seven-task average reverses the last two methods at 175B, with W8A8 at 35.5% and ZeroQuant at 35.8%. Preserve the task denominator when citing the ranking.
