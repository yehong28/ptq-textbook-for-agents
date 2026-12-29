# The Double-Edged Role of Mean Bias in FP4 LLM Pretraining

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: one author reminder, one reviewer follow-up, chair report and decision. The substantive rebuttal cited in discussion is missing.

[Manuscript](https://openreview.net/pdf?id=6xNJZSLSjl#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6xNJZSLSjl) · [Chair](https://openreview.net/forum?id=6xNJZSLSjl&noteId=lr09ZkwtKZ) · [Reject](https://openreview.net/forum?id=6xNJZSLSjl&noteId=tz85apNe3y)

## A useful decomposition can leave causal direction open

Averis studies FP4 pretraining. A large value can set the scale of an entire block, costing resolution for its neighbors. The authors report that in late, deep Qwen3-0.6B activations the feature-wise mean points close to the leading singular direction and accounts for a high squared-magnitude ratio among the largest entries (pp. 2–4). Theorem 1 (pp. 5–6) shows how shifting a Gaussian column away from zero increases its probability of exceeding an absolute threshold. Appendix E (p. 19) explicitly stops short of determining block maxima.

[YJWR](https://openreview.net/forum?id=6xNJZSLSjl&noteId=LAhOaCLrj5) offers an alternative explanation. If one channel is consistently large with the same sign across tokens, it will dominate both the mean and the singular direction. Both diagnostics could arise from that familiar pattern. The squared component ratios on p. 4 also omit the cross term in the square of the sum, so they need not add to one. A better experiment would change sign coherence while holding individual magnitudes and the block layout fixed. Raw block maxima must stay fixed. The more interesting measurement is how centering changes the scales and errors under that manipulation.

## The operation depends on the order

Averis separates means and residuals for activations and output gradients, per expert after dispatch in MoE. It quantizes both to FP4. For forward and input-gradient products, appending the mean as a row permits one matrix multiply followed by broadcast addition. The two-term weight gradient follows from exact centering **before** quantization (pp. 6–7, 22–23). Table 8 (p. 26) favors omitting the induced cross terms in three projections at one checkpoint over ten stochastic rounding trials.

[jPhX](https://openreview.net/forum?id=6xNJZSLSjl&noteId=IKsFRZCfgR) asks whether the reported simulator subtracts a rounded mean instead. That could leave a residual mean even before residual quantization. The reviewer requests order verification, higher-precision mean controls, the exact Hadamard placement, matched FP8 and a runtime breakdown at actual local shapes. Single-token inference is a limiting case where centering leaves zero residual. YJWR also asks for evidence across layers, comparison directions and a separate gradient ablation. Appendix D’s representative gradient error changes only from 13.6% to 13.5%.

## Match the cost and the horizon

Table 1 (p. 8) reports simulated 100B-token runs. Dense-model loss gaps versus BF16 fall from 2.05% with Hadamard to 1.19% with Averis, yet downstream means differ by only 0.09 points. Table 3 (p. 9) separately measures native step overhead of 2.01% and 2.20% over vanilla NVFP4. YJWR asks for repeated training, equal-time comparisons and storage accounting for the extra row. Its fractional cost depends on local token count, particularly after routing.

[c3nb](https://openreview.net/forum?id=6xNJZSLSjl&noteId=ruEUEL66fQ) seeks comparisons with spectral and mean-centering work including Metis and NSNQuant, a connection to microscaling and a direct bridge from tail theory to quantization error. Related work does appear on p. 9. [c3nb raised the rating](https://openreview.net/forum?id=6xNJZSLSjl&noteId=fThDIYGsH2) while suggesting an NSN-style alternative might improve on Averis. The cited comparison is absent from the archive. Only an [author reminder](https://openreview.net/forum?id=6xNJZSLSjl&noteId=BWEnQ1h24z) survives. The [chair](https://openreview.net/forum?id=6xNJZSLSjl&noteId=lr09ZkwtKZ) reports early multi-seed evidence and a short late intervention, leaving 100B-token reliability and causal attribution unresolved.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [YJWR](https://openreview.net/forum?id=6xNJZSLSjl&noteId=LAhOaCLrj5) | 70 | substantive | Gives a common-channel explanation for agreement of the mean and singular direction. A direct rival to the proposed mechanism. |
| [c3nb](https://openreview.net/forum?id=6xNJZSLSjl&noteId=ruEUEL66fQ) | 70 | substantive | Relates mean centering to specific prior work and updates after considering what the added correction contributes. |
| [jPhX](https://openreview.net/forum?id=6xNJZSLSjl&noteId=IKsFRZCfgR) | 70 | substantive | Identifies residual bias before rounding if the simulator subtracts an already rounded mean. A concrete ordering check. |

<!-- checked pages=1-26 reviews=all discussion=all -->
