# WUSH-KV — KV Cache Quantization with Data-Adaptive Transforms

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and appendices. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=BQw5Oc71cg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BQw5Oc71cg) · [Chair](https://openreview.net/forum?id=BQw5Oc71cg&noteId=lEU7CGUlFl) · [Reject](https://openreview.net/forum?id=BQw5Oc71cg&noteId=a9i8ZSK0Su)

## A transform and the quantizer that uses it

The authors ask whether a cache should be compressed according to how later computation uses each stored vector. Their adaptation of WUSH builds separate transforms from key and query statistics, and from value statistics and the output projection (Eq. 4, p. 4). They fold the value transform into weights. An unrestricted key transform runs after rotary embeddings, since moving it through fixed normalization and rotations would sharply constrain what it can change (Appendix A, pp. 12–13). An attention-aware variant reduces geometric mean two-bit module error further, from 0.208 to 0.195, but the authors retain the simpler design (§5.1, pp. 6–7).

A crucial distinction runs through the evidence. Theorem 2 (p. 5 and pp. 13–18) gives an asymptotic comparison for undamped transforms and QuEST, conditional on modeled rounding, tail and alignment assumptions, and restricted to sensitivity-balanced competitors. Table 1 (p. 7) uses QuEST with damping and shows Qwen3-8B perplexity of 10.51 versus 13.74 for OSCAR at two bits. The downstream system uses an asymmetric quantizer. Holding WUSH-KV and calibration fixed, Table 3 (p. 22) improves AIME accuracy from 28.9 to 46.7 by switching from QuEST to the OSCAR-style quantizer, despite QuEST's lower local error (p. 21).

## Three judgments on the added evidence

- [rPkL](https://openreview.net/forum?id=BQw5Oc71cg&noteId=4K4pQRzGLU) asked for another family and matched throughput. The [reply](https://openreview.net/forum?id=BQw5Oc71cg&noteId=2zRwBNw0zL) adds Granite-4.2-8B, with three higher means and one tie against OSCAR. On a B300 at 64K and batch one, Qwen3-8B reaches 74.0 tokens/s versus 74.4 for OSCAR and 33.8 for BF16. [rPkL maintained acceptance](https://openreview.net/forum?id=BQw5Oc71cg&noteId=GER8isKUgJ). The gain over OSCAR concerns accuracy at similar speed.
- [D9xd](https://openreview.net/forum?id=BQw5Oc71cg&noteId=WD0nkalmJT) also questioned how much was new. [The authors](https://openreview.net/forum?id=BQw5Oc71cg&noteId=PQt8jYDou7) emphasized the one-sided formulation, attention sensitivities, folding analysis and clipping result. The [chair](https://openreview.net/forum?id=BQw5Oc71cg&noteId=lEU7CGUlFl) reports that technical questions were addressed but D9xd retained concerns about readiness. The archive contains the [chair’s follow-up request](https://openreview.net/forum?id=BQw5Oc71cg&noteId=nbOvFUdymS) without a direct reviewer reply.
- [ymTq](https://openreview.net/forum?id=BQw5Oc71cg&noteId=YmHcYi6pSv) raised prior art, missing baselines, theory, calibration sensitivity, model dependence and memory. The [first response](https://openreview.net/forum?id=BQw5Oc71cg&noteId=Ex0Nz9LkeS) adds same-quantizer downstream comparisons and estimates 2.25 bits per compressed element including scale and zero point. Full-precision windows still contribute. The [second response](https://openreview.net/forum?id=BQw5Oc71cg&noteId=KKPetW1liB) finds similar perplexity after same-budget C4 calibration but leaves the small GPQA calibration failure confounded by sample count. It also corrects a YaRN mismatch. The new 32B means favor WUSH-KV in all four tasks, superseding Table 2's mixed ranking. [ymTq maintained the rating](https://openreview.net/forum?id=BQw5Oc71cg&noteId=QsWJNo8uWI) despite the correction, citing reliability and novelty. [The authors clarified](https://openreview.net/forum?id=BQw5Oc71cg&noteId=3JnEcVHp3R) that post-RoPE placement itself was prior practice.

## Why the distinction mattered

The [chair](https://openreview.net/forum?id=BQw5Oc71cg&noteId=lEU7CGUlFl) credited deployment evidence yet judged the adaptation expected. There *is* experimental support with QuEST. The weakness is carrying that guarantee to the better-performing downstream package. When borrowing a component, report a crossed comparison under each quantizer and calibration budget. Here the cost of changing the quantizer alone exceeds the observed AIME margin between the two main packages. That makes the interaction a scientific question in its own right.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [D9xd](https://openreview.net/forum?id=BQw5Oc71cg&noteId=WD0nkalmJT) | 60 | mixed | Raises a specific novelty question. The final position is reported through the chair, limiting interpretation. |
| [ymTq](https://openreview.net/forum?id=BQw5Oc71cg&noteId=YmHcYi6pSv) | 70 | substantive | Revisits the implementation mismatch after additional baselines and distinguishes a favorable result from a trustworthy comparison. |
| [rPkL](https://openreview.net/forum?id=BQw5Oc71cg&noteId=4K4pQRzGLU) | 60 | substantive | Requests throughput at equal conditions and another model family. The posted acceptance gives limited detail. |

<!-- checked pages=1-23 reviews=all discussion=all -->
