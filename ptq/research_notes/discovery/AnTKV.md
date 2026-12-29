# AnTKV: Anchor Token-Aware Sub-Bit Vector Quantization for KV Cache in Large Language Models

[Primary paper, 2506.19505v2](https://arxiv.org/html/2506.19505v2). §3 introduction, §§3.1 and 3.3, §§4–5, Appendix F Tables 2–3, Appendix G narrative and H.3, HTML.

## Buying protection for selected tokens

[§§3–4](https://arxiv.org/html/2506.19505v2#S3) combine gradient-weighted clustering of key/value subvectors with runtime protection of influential tokens. Calibration uses 128 × 2,048 WikiText2 tokens. A separate GPU operation after modified FlashAttention scores candidates. The number protected depends on the task.

[Table 1](https://arxiv.org/html/2506.19505v2#S4) reports Llama 3 8B C4 perplexity at nominal 1 bit. Without anchors it is 74.47. Preserving 1% in FP16 gives 12.51, still above 7.10 for FP16. The 1-bit label excludes centroids. Under an ideal replacement layout, 99% × 1 + 1% × 16 gives **1.15 bits** per scalar before positions, padding and centroids.

LongBench uses 64 anchors and a 32-token sliding window, with full-precision attention during prefill. §4.4’s 840K-token capacity needs in-place operations and nominal 0.375-bit coding on one A100 80 GB. Throughput was measured at 1K context. These measurements answer different questions.

## Is selection doing the work?

Compare [ZipCache](../../papers/ZipCacheKV.md) saliency, AnTKV scores, a random subset and recent-token retention at equal reserved bytes on one frozen codebook. Repeat with C4-trained centroids. At 1 bit, Appendix F Table 3 shows TREC moving from 38.67 to 42.33 as calibration switches from WikiText2 to C4. If the score ranking changes substantially across calibration sources, test whether training and online selection need separate robustness controls. Compare measured bytes with [TurboQuant](TurboQuant.md) before ranking their rate–quality curves.

**Remaining checks** — Full online score derivation, plots, current code release and measured packed bytes.
