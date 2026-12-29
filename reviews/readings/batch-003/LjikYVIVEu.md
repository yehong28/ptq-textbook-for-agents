# AdaPivot: An Adaptive Core-Tail Representation for Low-Bit LLM Quantization
Coverage | Paper: submitted extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=LjikYVIVEu) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=LjikYVIVEu&noteId=XEmOMaRDaS)

## The attractive hypothesis and its smaller rival

The authors see a dense core, sparse tail and a nearly empty interval separating them in selected histograms [Figure 1](https://openreview.net/pdf?id=LjikYVIVEu#page=2). The proposed code assigns C magnitude levels to an evenly spaced core, then starts a second evenly spaced grid at an independently chosen origin. The negative-zero code supplies an additional negative endpoint. In the integer variant, one FP16 scale and three bytes encode the geometry. The example [Figure 2](https://openreview.net/pdf?id=LjikYVIVEu#page=4) decodes a four-bit code to a coefficient as large in magnitude as 16. An integer coefficient therefore does not guarantee a direct INT4 multiply.

[Sections 3.2–3.3](https://openreview.net/pdf?id=LjikYVIVEu#page=4) describe alternating assignments and weighted least squares. Convexity in [Appendix A](https://openreview.net/pdf?id=LjikYVIVEu#page=13) applies after fixing assignments. [Algorithms 1–3](https://openreview.net/pdf?id=LjikYVIVEu#page=14) matter for attribution. Activation geometry and asymmetric clipping are fitted offline, using channel importance aggregated over consuming weights. Inference recomputes the scale. Weight fitting searches initialized integer candidates, tests the rounded stored scale and hands the selected grid to GPTQ on quantized inputs. Optional equivalent transforms, weight clipping and activation gains complicate comparisons when switches differ. Attention probabilities retain original precision while Q, K and V use token-head groups.

The smaller rival hypothesis is that **variable tail spacing alone explains most of the benefit**. [Tables 3–5](https://openreview.net/pdf?id=LjikYVIVEu#page=8) are the deciding evidence on Llama2-13B W4A4. Uniform gives 127.50 WikiText-2 perplexity. A fixed unit tail stride with adaptive allocation and pivot gives 48.86. Fixing the pivot to eliminate the extra gap while allowing stride adaptation gives 7.55. The full method gives 7.15. The middle two conditions change multiple freedoms, so treating those rows as a cumulative decomposition overstates what they isolate. Fixing C = 4 alone gives 7.23 and fixing S = 6 alone gives 7.37. Their joint fixed setting remains an open control.

## The actual objections

- [kZXy](https://openreview.net/forum?id=LjikYVIVEu&noteId=uEgK9DPLD8) credits interpretability and large-model results while asking what the piecewise constraints buy against fixed grids, learned codebooks, LLM-FP4, BiE or BlockDialect. They ask for a prevalence statistic for the gap, a consistent reconstruction pipeline, a deployment path, Qwen competitors and a redundant-zero ablation. [Table 6](https://openreview.net/pdf?id=LjikYVIVEu#page=9) compares endpoint signs only. The negative endpoint improves mean accuracy from 62.88 to 64.09 while the positive endpoint gives better WikiText-2 perplexity, 7.04 versus 7.15. Neither estimates the gain from adding the endpoint.
- [z83r](https://openreview.net/forum?id=LjikYVIVEu&noteId=PqrslFscUS) emphasizes older tail observations and a distribution mismatch favoring flexible formats when groups are large. Requested controls include native FP4, rotations, smoothing, low-rank correction, broader GPTQ comparisons and optimized GEMM. [Table S1](https://openreview.net/pdf?id=LjikYVIVEu#page=17) does hold GPTQ-style propagation in common for a weight-only comparison at group 128. WikiText-2 moves from 5.02 to 4.97. AWQ appears with missing cells. This cannot attribute the much larger W4A4 changes to the format alone.
- [fRN5](https://openreview.net/forum?id=LjikYVIVEu&noteId=nn1q69CUMl) credits the Llama2 gains over SliderQuant in [Table 1](https://openreview.net/pdf?id=LjikYVIVEu#page=7), from 59.82 to 64.09 at 13B and 63.28 to 70.76 at 70B. They ask at what granularity the apparent gap exists and whether it survives scaling at 16- or 32-value groups. They also request the actual multiply datatype, measured throughput and explicit identification of simulation. On 7B the mean accuracy edge is just 0.11 points and both perplexities favor SliderQuant. Qwen rows lack this comparator.

The [chair](https://openreview.net/forum?id=LjikYVIVEu&noteId=vKmNq3phik) reports extensive rebuttal discussion, a practical GPU path and substantially smaller gains against NVFP4/MXFP4 at equal effective bits. **Those exchanges are absent from the local archive.** Treat these as chair assessments. The reported 40-bit weight metadata [Eq. 9 and following text](https://openreview.net/pdf?id=LjikYVIVEu#page=6) implies 6.5 bits per weight at group 16 and 5.25 at group 32 if stored independently. Activation metadata has different sharing.

For the textbook, keep the spacing result conditional. Measure density gaps within actual scaling groups on held-out tensors, stratify by tail mass and compare gap-enabled and gap-disabled fits at identical stride freedom, metadata and GPTQ settings. If gap strength fails to predict incremental benefit, an interpretable codebook may still work without validating the visual origin story.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [kZXy](https://openreview.net/forum?id=LjikYVIVEu&noteId=uEgK9DPLD8) | 60 | substantive | Contrasts the constrained grid with learned codebooks and other flexible formats. Limited evidence beyond the proposed comparisons. |
| [z83r](https://openreview.net/forum?id=LjikYVIVEu&noteId=PqrslFscUS) | 70 | substantive | Identifies the large-group distribution mismatch that might favor flexibility and asks for nuisance controls including rotations. |
| [fRN5](https://openreview.net/forum?id=LjikYVIVEu&noteId=nn1q69CUMl) | 60 | substantive | Questions the granularity of the gap despite the favorable large-model results. No independent rerun apparent. |

<!-- checked pages=1-17 reviews=all discussion=all -->
