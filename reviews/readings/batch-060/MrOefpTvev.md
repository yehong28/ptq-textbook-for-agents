# Rethinking Texture Patterns in Transformer Neural NetWork for Medical Image Analysis
Coverage | Paper: archived extracted text pp. 1–13 of 13 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=MrOefpTvev) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=MrOefpTvev&noteId=8uxiXcverX)

## Can the intervention preserve geometry?

This paper concerns image descriptors and classification, outside weight PTQ. The authors want to supply texture information to a transformer by replacing the ordinary patch projection and appending handcrafted global features. [Sections 3.1–3.3](https://openreview.net/pdf?id=MrOefpTvev#page=4) describe three alternatives. One forms a histogram of magnitudes from two second-derivative responses. Another tabulates intensity pairs in four directions. The branch labeled VQ projects nine neighborhood components onto two principal axes and histograms their magnitudes. [Page 6](https://openreview.net/pdf?id=MrOefpTvev#page=6) introduces cluster indices conceptually but does not specify a learned codebook or nearest-code assignment for the implementation.

The geometry premise is testable. Reshaping an ordered patch into a vector is invertible before projection. A histogram of magnitudes preserves frequency while losing the locations of those responses. In [§3.3](https://openreview.net/pdf?id=MrOefpTvev#page=7) the proposed matrix descriptors themselves undergo flattening. The defensible hypothesis is that a chosen local statistic supplies a useful prior under limited training data.

## What a reproduction would have to resolve

- [M5DR](https://openreview.net/forum?id=MrOefpTvev&noteId=Rf0LWMt3R3) asks which quantities are learned, how position is injected, whether features are reused, and why the GPU operations are special. The reviewer traces ambiguous grid notation, intensity bins, neighborhood dimensions, source attribution, cohort counts and the two image sizes. [Section 4](https://openreview.net/pdf?id=MrOefpTvev#page=7) gives 28×28 then 72×72. A possible second resizing would change local differences and cannot recreate native detail. [Figures 4 and 6](https://openreview.net/pdf?id=MrOefpTvev#page=8) refer to adding shape features despite §4.3 saying only texture is used because masks are unavailable. The [appendix list](https://openreview.net/pdf?id=MrOefpTvev#page=13) contains texture statistics. The reviewer records retaining the score after reading peer reports.
- [ej1o](https://openreview.net/forum?id=MrOefpTvev&noteId=OvunfPScsx) proposes a learned convolutional front end and task-specific competitors, asks what the chosen descriptors omit and questions the reason for using them in both modalities. [Table 1](https://openreview.net/pdf?id=MrOefpTvev#page=9) makes this concrete. The VQ branch has the highest breast AUC, 0.817, contrary to the GLCM preference in §4.3, but its pneumonia AUC 0.907 trails ViT's 0.917. The latter task favors Laplacian at 0.964.
- [yqHn](https://openreview.net/forum?id=MrOefpTvev&noteId=EBB9woimM1) asks whether the proposed layer is preprocessing, whether evidence supports spatial loss, and how resolution and comparison figures affect the claim. The training text also names AdamW for TxTN and Adam for comparators, plus a 0.1 validation fraction alongside the 6:2:2 split. Resolve these differences before comparing small gaps.

[The chair](https://openreview.net/forum?id=MrOefpTvev&noteId=Mt2KNiAvSc) reports no reply and insufficient validation. Preserve the modality interaction as exploratory. Match resizing, split, optimizer and descriptor length. Compare cached descriptors with the same operations inside the network, then vary the global branch independently. Measure whether rearranging neighborhoods while preserving descriptor histograms changes accuracy. That isolates what geometry the representation can actually use.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [M5DR](https://openreview.net/forum?id=MrOefpTvev&noteId=Rf0LWMt3R3) | 70 | substantive | Cross-references sizes, filtering, discrete grid, positioning and missing data counts. A suggested shape ablation still needs reconciliation with the no-mask statement. |
| [ej1o](https://openreview.net/forum?id=MrOefpTvev&noteId=OvunfPScsx) | 60 | substantive | Proposes a learned local-feature comparator and asks which texture statistic each branch captures. No direct test of the model-family generalization. |
| [yqHn](https://openreview.net/forum?id=MrOefpTvev&noteId=EBB9woimM1) | 60 | mixed | Challenges the premise and distinguishes preprocessing from new learning. The resolution objection lacks a sensitivity test. |

<!-- checked pages=1-13 reviews=all discussion=all -->
