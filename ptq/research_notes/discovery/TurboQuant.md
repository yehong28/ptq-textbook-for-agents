# TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate

[Primary paper, 2504.19874v1](https://arxiv.org/html/2504.19874v1). §1.3, §4 setup, end of §4.1, §§4.2–4.3 and Table 1 in HTML. Cross-checked PDF text p. 18.

## Distortion, recall and bytes answer different questions

[§1.3](https://arxiv.org/html/2504.19874v1#S1) describes two modes. One rotates vectors and scalar-quantizes coordinates. The other reserves a bit for a [QJL](../../papers/QJL.md) sketch of the residual to reduce inner-product bias. The guarantee concerns dot products before attention normalization.

[§4](https://arxiv.org/html/2504.19874v1#S4) uses one A100. Figure 4 labels both TurboQuant and the full Llama 3.1 8B Instruct cache at 0.997 recall, over 4K–104K contexts. Table 1 reports equal LongBench averages of 50.06 at nominal 3.5 and 16 bits. At 2.5 bits it reports 49.44. The text names LongBench-E while the caption says LongBench-V1.

## Verify the 2.5-bit row before reusing it

[PDF p. 18](https://arxiv.org/pdf/2504.19874v1#page=18) assigns 3 bits to 32 channels and 2 to 96. That totals 288 bits over 128 channels, or **2.25 bits**, leaving 32 bits unexplained relative to the stated 2.5. The measured rate is unresolved. Stored norms could consume additional space, but the formula lists only channel bits.

## Follow-up

Log resident cache bytes after prefill and after each decode block, including norms, outlier positions and any [KIVI](../../papers/KIVI.md) residual window. Keep generated-token handling identical. Compare the two modes on attention error, retrieval by depth and long-answer accuracy. If reducing dot-product bias leaves the same errors after softmax, preserving [anchor tokens](AnTKV.md) may be more valuable per byte.

**Remaining checks** — Formal proofs, visual heatmaps, ANN results, implementation details, actual packed cache and task aggregation weights.
