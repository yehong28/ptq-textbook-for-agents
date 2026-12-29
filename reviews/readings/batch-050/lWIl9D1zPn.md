# Hyperbolic Residual Quantization — Discrete Representations for Data with Latent Hierarchies

Coverage | Paper: pp. 1–20, all extracted text including references | Reviews: 4/4 | Discussion: 8/8 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · lWIl9D1zPn](https://openreview.net/pdf?id=lWIl9D1zPn) · [Reject](https://openreview.net/forum?id=lWIl9D1zPn&noteId=W5URM1bstZ)

## What did the geometry buy?

Hyperbolic residual quantization encodes an item with a series of codewords in the Poincaré ball. The authors expect prefixes to map to broader categories and further digits to subdivide them. The model selects nearest entries by hyperbolic distance and updates the residual with Möbius subtraction, but pays a Euclidean commitment penalty [§3, pp. 4–6](https://openreview.net/pdf?id=lWIl9D1zPn#page=4). A Transformer predicts hypernyms from fixed WordNet codes or recommends items encoded from descriptions. WordNet holds out links from a transitive closure [§4.1](https://openreview.net/pdf?id=lWIl9D1zPn#page=7), so success can include recovering relations implied by retained paths.

The striking WordNet difference of 64.6% versus 78.9% is 14.3 recall points and about 22% relative [Table 1](https://openreview.net/pdf?id=lWIl9D1zPn#page=6). In recommendation, Sports and Outdoors NDCG@10 goes from 1.50% to 1.48% while Recall@10 rises from 2.78% to 2.85% [Table 2](https://openreview.net/pdf?id=lWIl9D1zPn#page=8). The latter gain is about 2.5% relative, despite a printed 4%. The authors also acknowledge difficulty reproducing prior recommendation results [Appendix C.2](https://openreview.net/pdf?id=lWIl9D1zPn#page=17).

## How the reports split

- [6yTa](https://openreview.net/forum?id=lWIl9D1zPn&noteId=pIvvwKlqYm) values the WordNet gains but challenges the mixed metric, asks for HiT, the declining Euclidean baseline, a geometric residual explanation and direct hierarchy evidence. [The first reply](https://openreview.net/forum?id=lWIl9D1zPn&noteId=L6WsmjzwEJ) invokes local similarity and unreported instability. Even locally, the metric scale on [p. 3](https://openreview.net/pdf?id=lWIl9D1zPn#page=3) varies with radius. A nearest entry can be far away, and local scaling changes how examples are weighted. [The second](https://openreview.net/forum?id=lWIl9D1zPn&noteId=8kN47xCMcd) distinguishes candidate ranking from generating IDs and offers a hypothesis about dimension. [The third](https://openreview.net/forum?id=lWIl9D1zPn&noteId=OmU9KT8nnx) describes residuals as steps, leaving the inversion issue below open.
- [rJFw](https://openreview.net/forum?id=lWIl9D1zPn&noteId=rIGcaOhFT8) asks about HyperVQ, whether shared prefixes really help, coverage, Transformer performance and case studies. [The reply](https://openreview.net/forum?id=lWIl9D1zPn&noteId=rjBtSI6RPL) distinguishes residual composition from the underlying quantizer and argues that the latter can be swapped. [The follow-up](https://openreview.net/forum?id=lWIl9D1zPn&noteId=MMKge5EQCP) points to the existing downstream task and new [manual analysis, pp. 18–19](https://openreview.net/pdf?id=lWIl9D1zPn#page=18). A hair-care prefix supports interpretability in one instance. With 256 first codes and around ten categories, aggregate purity should also be compared to Euclidean codes at matched frequencies.
- [brqf](https://openreview.net/forum?id=lWIl9D1zPn&noteId=8QUq2exUm6) requests broader theory, citations, baselines and reproducible code, questioning dot products, loss placement and numbering. [The authors](https://openreview.net/forum?id=lWIl9D1zPn&noteId=u4Wutq2EHD) provide HIHPQ numbers below both variants. [Their clarification](https://openreview.net/forum?id=lWIl9D1zPn&noteId=Jfr7dq37Hd) confines contrastive learning to supervised hierarchy modeling and cites precedents for Euclidean distance. They identify libraries but report proprietary code.
- [cMFE](https://openreview.net/forum?id=lWIl9D1zPn&noteId=vVxpgHMBbH), scoring 8 against two 2s, asks how weak hierarchies and cost affect the result. [The response](https://openreview.net/forum?id=lWIl9D1zPn&noteId=At4q7BnPmD) expects smaller benefits there and confirms float64 dependence [p. 20](https://openreview.net/pdf?id=lWIl9D1zPn#page=20). A spanning tree's existence hardly establishes a meaningful taxonomy.

The [chair](https://openreview.net/forum?id=lWIl9D1zPn&noteId=kKsd0gMmBe) finds the added hierarchy evidence convincing, still seeking a fixed codebook, a continuous encoder control and measured loss stability. Projected score changes remain estimates.

## Transfer

Check a claimed exact identity before attributing downstream behavior. At curvature parameter one, take input (0.5, 0) and first code (0, 0.5). By the printed subtraction, the residual is (10/17, −6/17). Put precisely that residual in the final codebook. Adding first code then residual gives (15/26, 5/13), contradicting [p. 5](https://openreview.net/pdf?id=lWIl9D1zPn#page=5). The geometric interpretation needs repair even if the measured retrieval result holds.

[Appendix H](https://openreview.net/pdf?id=lWIl9D1zPn#page=20) reports manuscript polishing. [Appendix B](https://openreview.net/pdf?id=lWIl9D1zPn#page=15) separately reports Claude-generated movie descriptions, relevant to the data provenance.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 6yTa](https://openreview.net/forum?id=lWIl9D1zPn&noteId=pIvvwKlqYm) | 70 | substantive | Locates an exact mismatch between assignment and training metrics and offers regularization as a rival explanation. The suggested ranking baseline answers a different question. |
| [Reviewer rJFw](https://openreview.net/forum?id=lWIl9D1zPn&noteId=rIGcaOhFT8) | 50 | mixed | Asks for taxonomy checks and HyperVQ. The Transformer evaluation already appears in both tasks. |
| [Reviewer brqf](https://openreview.net/forum?id=lWIl9D1zPn&noteId=8QUq2exUm6) | 60 | mixed | Elicits HIHPQ and code availability details. Conflates the supervised objective with the discovery setup. |
| [Reviewer cMFE](https://openreview.net/forum?id=lWIl9D1zPn&noteId=vVxpgHMBbH) | 50 | mixed | Flags weak hierarchy and practical precision. Characterizes the mixed table as uniformly significant without testing. |

<!-- checked pages=1-20 reviews=all discussion=all -->
