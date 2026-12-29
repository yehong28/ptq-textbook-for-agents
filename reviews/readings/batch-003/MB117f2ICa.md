# Theoretically Scaled Quantization: A Data-Free Analytical Framework for LLMs
Coverage | Paper: archived extracted text pp. 1–22 of 22 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=MB117f2ICa) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=MB117f2ICa&noteId=PtF1dZJysj)

## Why geometric scaling might work

[§§1–3.3, pp. 1–3](https://openreview.net/pdf?id=MB117f2ICa#page=1) ask whether a checkpoint alone can supply good nonuniform scales. For each row with maximum absolute weight M, split magnitudes at M/k, M/k² and so on. Starting with M divided by the largest signed code, shrink the step by k in each successive region and round there. Three regions and k near two give a particularly simple rule. Smaller weights enjoy a finer grid while only a row maximum and a shared k determine all scales. The region is needed again when decoding.

For fixed k, [Appendix A, pp. 10–15](https://openreview.net/pdf?id=MB117f2ICa#page=10) approximates squared error within a region by the squared step divided by 12. Relative to one uniform scale the proxy becomes a sum of regional probability masses discounted by successive powers of 1/k². It is computable from actual weights. A second approximation in [Appendix B, pp. 16–21](https://openreview.net/pdf?id=MB117f2ICa#page=16) substitutes Gaussian region probabilities to get a scalar stationarity equation involving the maximum divided by the standard deviation. [Table 2, p. 6](https://openreview.net/pdf?id=MB117f2ICa#page=6) reports 1.99 for the three-region solution against 2.00 by empirical proxy search on Llama-3.2-3B. A necessary stationarity condition still requires solving for k. The paper needs to specify how per-row dynamic ranges yield its single global k.

## Three different senses of better

* The deterministic half-step error envelope in [§3.4, p. 4](https://openreview.net/pdf?id=MB117f2ICa#page=4) shrinks in the inner regions. The bound on relative error outside the innermost region follows from its lower magnitude threshold. A bound can improve while an individual reconstruction gets worse.
* The proxy decreases weakly when an extra region is added. The strict inequality in [Theorem A.3, p. 13](https://openreview.net/pdf?id=MB117f2ICa#page=13) requires positive mass outside region one. If all weights have magnitude M, equality holds. Even strict proxy improvement can accompany higher measured MSE. Take magnitudes 7 and 1, a four-bit signed maximum code of 7, two regions and k of 1.6. The uniform grid represents both exactly. The inner step of 0.625 sends 1 to 1.25. Theorem A.5 also assumes the partition becomes fine. Counting more regions alone leaves the outer interval fixed at fixed k. Continuity and Rolle's theorem in [B.10, p. 19](https://openreview.net/pdf?id=MB117f2ICa#page=19) cannot establish a unique peak.
* [Tables 5–7, pp. 8–9](https://openreview.net/pdf?id=MB117f2ICa#page=8) report small task-level gains against AWQ-32. Llama-3.1-8B three-bit perplexity moves from 6.49 to 6.37 and the seven-task mean from 58.49 to 59.17. Two-bit perplexity of 19.42 remains far from FP16 at 5.53 despite avoiding the reported baseline collapse.

## What the reviews change

[kNzz](https://openreview.net/forum?id=MB117f2ICa&noteId=yleTV2visP) disputes storage parity. AWQ W4 with group size 32 and 20 metadata bits per group costs 4.625 bits per weight before coding. [§4.2, p. 7](https://openreview.net/pdf?id=MB117f2ICa#page=7) explicitly says all methods use rANS. Table 5 supplies one shared bit figure reaching 4.8. This discrepancy needs byte counts per method, including frequency tables, padding and scales. Entropy coding can incur overhead on short groups. The table alone cannot establish that AWQ was left uncoded.

[swpB](https://openreview.net/forum?id=MB117f2ICa&noteId=SufuHYhSAs) values the calibration-free reduction and asks where the high-resolution approximation fails by bit width and region count, whether heavy tails bias k, and how group scales, 30B-plus models and recurrent or expert models change the result. [Table 1, p. 5](https://openreview.net/pdf?id=MB117f2ICa#page=5) gives three aggregate MSE deviations of 0.071–4.52%. [Table 8, p. 16](https://openreview.net/pdf?id=MB117f2ICa#page=16) reports excess kurtosis around 0.89–3.96. Neither resolves row-level bias. The search family itself excludes alternative partitions.

[AwBR](https://openreview.net/forum?id=MB117f2ICa&noteId=0fFWepaYEy) points out the straightforward fixed-width implementation uses four code bits and two region bits. Compare six-bit baselines there, and GPTQ, GPTAQ and calibration-free HQQ at matched serialized sizes. [Table 4 and §4.4, pp. 7–8](https://openreview.net/pdf?id=MB117f2ICa#page=7) time loading, quantization and evaluation on pseudo-quantized FP16 weights, including 80 versus 31 minutes on Llama-3.1-8B. Joint-symbol decoding and conditional scaling during inference remain unmeasured. The [chair](https://openreview.net/forum?id=MB117f2ICa&noteId=WW6XDnTPsQ) records no author reply.

## Textbook test

Keep the geometric grid as a data-free candidate. On the same rows compare k fixed at two, the Gaussian root, the empirical proxy minimum and direct measured MSE minimization. Stratify their regret by tail weight and precision. Then compare decoded task quality at measured total bytes and serving speed. This separates the contribution of an analytical rule from the extra information carried by region labels.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [kNzz](https://openreview.net/forum?id=MB117f2ICa&noteId=yleTV2visP) | 60 | mixed | Computes explicit AWQ metadata cost. The paper also specifies entropy coding, which limits what a fixed-width calculation establishes. |
| [swpB](https://openreview.net/forum?id=MB117f2ICa&noteId=SufuHYhSAs) | 60 | substantive | Locates the uncertain regime of a high-resolution approximation in bit width, region count and tail shape. No empirical boundary check supplied. |
| [AwBR](https://openreview.net/forum?id=MB117f2ICa&noteId=0fFWepaYEy) | 70 | substantive | Counts the extra region bits and proposes distinct fixed-width and comparable coded baselines. This changes the comparison class. |

<!-- checked pages=1-22 reviews=all discussion=all -->
