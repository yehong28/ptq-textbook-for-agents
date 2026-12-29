# HyPIC — Rethinking Residual Representation for Progressive Image Compression

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all three author follow-up summaries, chair report and decision. The underlying rebuttals referenced in the summaries are absent.

[Manuscript](https://openreview.net/pdf?id=8PofdMCZz2#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8PofdMCZz2) · [Chair](https://openreview.net/forum?id=8PofdMCZz2&noteId=1CGMGIuaux) · [Reject](https://openreview.net/forum?id=8PofdMCZz2&noteId=jemWBWRTnu)

## When can perfect recovery make the reconstruction worse?

HyPIC sends a coarse image representation in three stages of vector quantization. A final refinement projects the remaining 256-channel latent residual to ten numbers per spatial location, codes these scalars and maps them back through learned directions. The same decoder serves all four prefixes (pp. 4–6). Under a local linear approximation, the decoder can reach only certain changes in image features. Within that space, the decoded effect determines the cost of coefficient errors. Equation 13 (p. 17) separates these terms. This motivates learning the correction directions jointly with the code.

Table 4 (p. 14) supplies a striking demonstration. Feeding the exact encoder latent into the frozen decoder achieves 22.59 dB PSNR on Kodak. The coded refinement gives 26.02 dB. [Li4J](https://openreview.net/forum?id=8PofdMCZz2&noteId=6jBQL1HKVA) finds the reversal valuable. [j3Wv](https://openreview.net/forum?id=8PofdMCZz2&noteId=t6mwCql5gh) points out that the decoder trained on the learned corrections could simply be better adapted to those inputs. Both observations hold. The test refutes the necessity of perfect latent recovery for this decoder. Independently optimized codecs could still rank differently. Indeed, in the five-stage vector-only model, bypassing quantization slightly improves LPIPS while worsening PSNR (Table 2, p. 8).

## The rate changes the conclusion too

At an interpolated correction payload of 0.075 bits per pixel, learned refinement reaches LPIPS 0.1488 against 0.1945 for PCA and 0.1832 for a decoder-aware channel selector. At 0.01 and 0.025, both channel selectors beat learned refinement (p. 15). At 0.025 the learned correction even worsens DISTS versus stopping at the prefix. These tests use a shared static correction coder and exclude the prefix cost.

Li4J requests a trained full-width scalar residual stage with a hyperprior, a width sweep on the main architecture, a single-model progression, details on activation choices and entropy heads, baseline provenance and higher-rate or unfamiliar content. Table 7 (p. 16) uses four VQ stages at 100,000 updates, well short of the three-stage model’s 1.5 million. The [author recap](https://openreview.net/forum?id=8PofdMCZz2&noteId=MvEYybKsje) states that both ProGIC rate–distortion and timing use their reimplementation and that a stage trajectory was provided. Its values are unavailable.

## Hold the prefix fixed and retrain the competitors

j3Wv cites precedents in DAC, FSQ and ProGIC. The [authors](https://openreview.net/forum?id=8PofdMCZz2&noteId=YEaZD8VJqg) describe an independently trained pure scalar model and additional Kodak comparisons including ARPC and EF-LIC. A pure scalar codec removes the vector prefix too. Retain identical prefix bits, retrain each candidate refinement and decoder, and compare at matched **total** rate including side information.

[8wWs](https://openreview.net/forum?id=8PofdMCZz2&noteId=1GvCSSE6xZ) also identifies hybrid and entropy-coding precedents, asks for diffusion baselines and questions whether the 6.39 ms decoding figure includes the spatial dependencies of Eq. 6 and actual entropy decoding. The [recap](https://openreview.net/forum?id=8PofdMCZz2&noteId=diCfpFl66g) mentions new comparisons and a distinction between likelihood and runtime paths. It leaves the timing boundary unclear here. The [chair](https://openreview.net/forum?id=8PofdMCZz2&noteId=1CGMGIuaux) credits stronger comparisons but rejects for limited isolation of the learned refinement’s contribution.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Li4J](https://openreview.net/forum?id=8PofdMCZz2&noteId=6jBQL1HKVA) | 60 | substantive | Asks for direct scalar coding of the same residual alongside the projection baselines. No matched result supplied. |
| [j3Wv](https://openreview.net/forum?id=8PofdMCZz2&noteId=t6mwCql5gh) | 70 | substantive | Identifies decoder adaptation as an alternative explanation for the reversal. This affects what the experiment establishes. |
| [8wWs](https://openreview.net/forum?id=8PofdMCZz2&noteId=1GvCSSE6xZ) | 70 | substantive | Follows conditional dependence in the entropy model into the reported decoding time and identifies specific hybrid precedents. |

<!-- checked pages=1-22 reviews=all discussion=all -->
