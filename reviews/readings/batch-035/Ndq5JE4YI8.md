# LOPA: Learning Local Subspaces for Privacy Protection in Split Federated Learning
Coverage | Paper: archived extracted text pp. 1–13 of 13 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=Ndq5JE4YI8) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=0SXXYsU17E)

## Did learning the bottleneck add privacy?

[Sections 3–4](https://openreview.net/pdf?id=Ndq5JE4YI8#page=4) assume the main server follows the split learning protocol but can retain uploaded activations. Each client freezes its front end for an offline fit, normalizes and pools activations, then estimates a between-class scatter matrix and a within-class penalty at corresponding spatial positions. [Eqs. 1–3](https://openreview.net/pdf?id=Ndq5JE4YI8#page=5) select 32 channel directions, warm a temporary classifier for 32 steps and jointly update it and the orthonormal basis for another 32. A distance-correlation penalty tries to reduce statistical dependence on raw images. [Eqs. 4–5](https://openreview.net/pdf?id=Ndq5JE4YI8#page=6) average projectors with sample weights and use the leading eigenspace as a shared fixed filter. The client network keeps learning behind the filter. Projecting back to original channel space and upsampling preserve the transmitted tensor shape.

[Tables 1–2](https://openreview.net/pdf?id=Ndq5JE4YI8#page=7) cover three MobileNet clients, Dirichlet concentration 1 and three seeds. For CelebA smile classification accuracy rises from 89.02% to 89.78%, while FORA reconstruction identity similarity drops from 0.595 to 0.110. [Appendix A.2](https://openreview.net/pdf?id=Ndq5JE4YI8#page=12) separately evaluates a fixed-model inverse using disjoint auxiliary and target sets. Identity similarity falls from 0.780 to 0.144 there. These are measured reconstruction outcomes. They leave open leakage through preserved attributes and other observables. The [author disclosure](https://openreview.net/pdf?id=Ndq5JE4YI8#page=10) identifies AI-assisted translation and information retrieval.

## What the reviews isolate

* [nXRs](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=X8V8ffuZOX) identifies the critical control in [Table 4](https://openreview.net/pdf?id=Ndq5JE4YI8#page=9). A random orthogonal basis with neither initialization nor tuning yields CelebA LPIPS 0.623 versus 0.624 for the full method and identity similarity 0.107 versus 0.110. Classification gains over the random control are 0.75, 0.44 and 0.66 points across datasets. The reported means lack intervals. The reviewer also asks for NoPeek and ResSFL. To isolate calibration, hold the scatter initialization, number of classifier updates, pooling and rank fixed and remove only distance correlation. The current ablation drops the classification tuning too.
* [9AwA](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=QRG35xLD46) asks why class separation should suppress reconstruction and whether projector aggregation preserves client-specific gains. Basis invariance is useful algebraically, yet a shared leading direction can favor a large client. Compare each client's accuracy and reconstruction metrics immediately before and after aggregation, and again after online training. The suggested Dirichlet 0.1 condition targets a real boundary. On a single-class client every class mean equals its global local mean and the between-class term vanishes.
* [gWRr](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=E93DMAXZAW) requests scale, heterogeneity, matched baselines and online costs. [Table 6](https://openreview.net/pdf?id=Ndq5JE4YI8#page=13) reports up to 5.16 seconds for initialization. It gives neither incremental filtering and backward time nor end-to-end traffic including projector exchange. The reviewer also asks about the offset 1.0001. A unit coefficient vector mapped by an orthonormal basis has components bounded by one in magnitude, so this constant ensures positivity. It adds no secrecy. Its downstream optimization effect remains empirical.

The [chair](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=mIcTUApv7J) reports partial rebuttal progress on baselines and scaling to twenty clients but continued concern about pooling and modest utility gains. Neither the responses nor those later reviewer remarks appear in the archived notes. The submitted appendix is present. Treat the larger experiment as chair-reported.

For PTQ transfer the matched structural control. Cross random and learned subspaces with identical rank, pooling and precision. Compare task utility and unwanted information separately, then count actual bytes sent. Structural information loss, calibration gains and communication savings require three different measurements.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [gWRr](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=E93DMAXZAW) | 60 | substantive | Distinguishes setup memory from online filtering and projector traffic, and identifies missing baselines. The suggested delta sweep overlooks the immediate positivity rationale. |
| [nXRs](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=X8V8ffuZOX) | 60 | substantive | Uses the untuned random control to challenge the marginal privacy contribution. The concern is focused but does not separate loss terms. |
| [9AwA](https://openreview.net/forum?id=Ndq5JE4YI8&noteId=QRG35xLD46) | 70 | substantive | Connects the random control to a before-and-after aggregation comparison and specifies a heterogeneity stress test. The later exchange is available only through the chair. |

<!-- checked pages=1-13 reviews=all discussion=all -->
