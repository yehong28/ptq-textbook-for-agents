# Interpretable Latent Distributions Using Space-Filling Curves
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 3 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RC2h1WQvPo) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=RC2h1WQvPo&noteId=YVUzyd9kgb)

## Three different claims about order

[Sections 1–2](https://openreview.net/pdf?id=RC2h1WQvPo#page=2) take the existing Vali and Bäckström space-filling vector quantizer into the latent spaces of frozen GANs. Browse neighboring prototypes, assign a semantic name to a difference and apply it elsewhere. [Equations 2–5](https://openreview.net/pdf?id=RC2h1WQvPo#page=4) train by sampling a point on each segment, selecting the closest sample and updating both endpoints. Inference projects onto lines adjacent to the nearest vertex. This restricts the search and an unconstrained projection can leave the segment. The objective concerns geometric proximity. Semantic adjacency, transfer of a particular edit and preservation of unrelated features each require an additional test.

[Section 3](https://openreview.net/pdf?id=RC2h1WQvPo#page=5) grows the codebook recursively from two to twelve bits. In [Figure 3](https://openreview.net/pdf?id=RC2h1WQvPo#page=6) a quarter of the prototypes go to horses despite balanced CIFAR-10 sampling. Prototype frequency can reflect spread within a class. [Figures 5–7](https://openreview.net/pdf?id=RC2h1WQvPo#page=7) require human selection of directions and layers. The comparison with GANSpace varies the smile step convention. [Figure 9](https://openreview.net/pdf?id=RC2h1WQvPo#page=9) compares post-sorting ordinary VQ by two traveling salesman heuristics on three toy distributions. As joint learning moves the prototypes, this comparison conflates position and order.

## What the reviewers separated

[Bd8w](https://openreview.net/forum?id=RC2h1WQvPo&noteId=WbtCIv280O) appreciated clustering but raised overlap with the cited speech paper and vulnerability to selection. The [answer](https://openreview.net/forum?id=RC2h1WQvPo&noteId=smMT0mdLVj) identifies nonorthogonal directions, ordering and controllable augmentation as additions. [Bd8w maintained 3](https://openreview.net/forum?id=RC2h1WQvPo&noteId=KM7kYhK2H5) because the original method still does the lifting and visual success alone leaves the new empirical claims open. The [chair](https://openreview.net/forum?id=RC2h1WQvPo&noteId=U7AE09tKV6) could recommend rejection independently of any possible text overlap. The record does not establish misconduct.

[XT3P](https://openreview.net/forum?id=RC2h1WQvPo&noteId=E0hQTARTmt) identified Deep Curvilinear Editing and WarpedGANSpace as missing comparisons and asked about label use, W+ and S. The authors [propose identity, side-effect and commutation errors](https://openreview.net/forum?id=RC2h1WQvPo&noteId=T6c0K95e5l) without reporting them and [explain the class argument](https://openreview.net/forum?id=RC2h1WQvPo&noteId=tIrvXtiZGN) as an integer for CIFAR-10 and empty elsewhere. This answers the conditioning question. Modifying selected W copies differs from learning a codebook for each layer or testing S. [XT3P retained 3](https://openreview.net/forum?id=RC2h1WQvPo&noteId=DzzcSZcHkg) and would have accepted initial measurements as progress.

[SucH](https://openreview.net/forum?id=RC2h1WQvPo&noteId=9adNisPmFO) credited frozen model reuse but found dog-only BigGAN examples, missing inversion, bitrate and quality tests. The [response](https://openreview.net/forum?id=RC2h1WQvPo&noteId=Z4g4DFhCD2) explains why more segments yield more candidates, raises inversion dependence and suggests orthogonal noise for diversity. [Follow-up](https://openreview.net/forum?id=RC2h1WQvPo&noteId=OQPvTkPo14) asks again for measurements. [Appendix A.2–4](https://openreview.net/pdf?id=RC2h1WQvPo#page=13) supplies a useful boundary already. Retriever edits transfer to huskies, while a different bicolor edit fails on several animal classes and larger steps introduce artifacts. Twenty points between deliberately chosen endpoints cannot estimate the frequency of usable intervals.

## Textbook correction

Count the search behind an interpretable codebook. Fix a target attribute, a budget of inspected edges and layers, and a target change magnitude before opening a held-out seed set. Score successful changes, unrelated drift and failures by class. Repeat with shuffled order on identical vertices and a geometrically sorted control. A useful browsing aid could survive even if edit transfer fails.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Bd8w](https://openreview.net/forum?id=RC2h1WQvPo&noteId=WbtCIv280O) | 70 | substantive | Identifies the cited precursor and evaluates proposed differences again after the reply. Overlap alone cannot settle the ethics question. |
| [XT3P](https://openreview.net/forum?id=RC2h1WQvPo&noteId=E0hQTARTmt) | 70 | substantive | Supplies two relevant comparison procedures and a concrete layer intervention. Conditional generation was partly clarified. |
| [SucH](https://openreview.net/forum?id=RC2h1WQvPo&noteId=9adNisPmFO) | 70 | substantive | Distinguishes searching over bitrates from ablating them and checks every outstanding test. Sampling quality has a narrower role in the editing claim. |

<!-- checked pages=1-15 reviews=all discussion=all -->
