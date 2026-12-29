# IO-SVD — Input-Output Whitened SVD for Adaptive-Rank LLM Compression

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. The chair confirms there was no rebuttal.

[Manuscript](https://openreview.net/pdf?id=aS9kIpVJSW#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aS9kIpVJSW) · [Chair](https://openreview.net/forum?id=aS9kIpVJSW&noteId=1NLpWq0uaZ) · [Reject](https://openreview.net/forum?id=aS9kIpVJSW&noteId=2xVzrgaY41)

## How much of a prediction survives conditioning on the top tokens?

IO-SVD seeks a low-rank model whose predictive distribution stays close to its teacher. It weights reconstruction errors by the input covariance on one side and output sensitivity on the other. The latter comes from a quadratic expansion of teacher KL, a linearization through subsequent layers and a separation of averaged input and output statistics. Truncated SVD solves this weighted surrogate at fixed rank (Eqs. 1–8, p. 4). The implementation renormalizes the teacher probabilities over the top K tokens and uses K backward probes to compute the reduced curvature (pp. 17–18).

At 80% retention on LLaMA-7B, Table 2 (p. 7) shows local relative mean squared error **rising** from 0.0371 to 0.0396 while output KL falls from 0.303 to 0.226. Ranks are matched. This is direct evidence that locally more accurate reconstructions can preserve predictions less well.

## Where the interpretation breaks

[qTjb](https://openreview.net/forum?id=aS9kIpVJSW&noteId=h3ddiggrEu) identified two distinct losses of information. First, conditioning can hide changes in the total probability mass of the selected tokens. For example, take probabilities (0.45, 0.45, 0.10) and (0.35, 0.35, 0.30). Both give (0.5, 0.5) conditional on the same top two tokens. The full KL is positive. A perplexity sweep over K (Figure 3, p. 8) cannot establish that the surrogate tracks full KL. Second, Algorithm 1 (p. 15) uses the magnitude of first-order loss changes to decide which layer drops its next component. If that loss is the same teacher KL, its gradient vanishes before any compression (Eq. 19, p. 16). The loss is unspecified. This is a conditional objection, leaving open that another calibration objective supplies a useful signal. The reviewer also requested matched starting factors, ranks, serialized bytes and seed variation.

[wRWB](https://openreview.net/forum?id=aS9kIpVJSW&noteId=mFPUGeuY7L) isolates the narrower scientific claim. Replacing a label-based Fisher estimate with predictive curvature should be tested against another two-sided estimator. In Table 6 (p. 8), with adaptive ranks at 60% retention, going from input-only to OBD-LLM brings perplexity from 11.65 to 9.90. The new estimator reaches 9.84. OBD-LLM is absent from the generation, acceptance and timing comparisons. The requested experiment would fix ranks and compare both estimators on those endpoints, including the cost of extra probes.

[GCJd](https://openreview.net/forum?id=aS9kIpVJSW&noteId=9pJ8vg1sug) asked for other two-sided methods and competing allocators in the same space, more consistent modern models and the extra cost of loss-aware remapping. Appendix H (pp. 22–23) already reports 25.74 added minutes at 40% pruning for that stage over plain IO-SVD. On GSM8K, standard remapping gives 60.28% pass@1 against 59.51% with loss-aware selection. Both beat plain IO-SVD at 20.59% and trail the original at 78.05% (Table 3, p. 7).

## Which model was timed?

Remapping saves checkpoint bytes. Loading restores FP16 (p. 20). The 4.31× decode result at batch 64 uses a different, unremapped setting and latent key/value caching, which other factorizations can use too. Weight compression alone gives 1.02× there (Table 12, p. 21). The [chair](https://openreview.net/forum?id=aS9kIpVJSW&noteId=1NLpWq0uaZ) cites incremental novelty and attribution in rejecting the paper. Preserve the equal-rank reversal as the discovery and require the closest two-sided comparator before assigning it to any specific curvature estimate.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [GCJd](https://openreview.net/forum?id=aS9kIpVJSW&noteId=9pJ8vg1sug) | 60 | substantive | Requests competing allocators within the same space and prices loss-aware remapping. Other requests mostly broaden model coverage. |
| [wRWB](https://openreview.net/forum?id=aS9kIpVJSW&noteId=mFPUGeuY7L) | 70 | substantive | Separates the choice of curvature estimate from the two-sided construction and holds rank allocation and remapping aside. |
| [qTjb](https://openreview.net/forum?id=aS9kIpVJSW&noteId=h3ddiggrEu) | 70 | substantive | Checks the small OBD-LLM gaps and identifies probability mass lost by conditioning. Specifies which settings must stay fixed. |

<!-- checked pages=1-23 reviews=all discussion=all -->
