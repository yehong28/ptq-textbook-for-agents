# GeST — Towards Building A Generative Pretrained Transformer for Learning Cellular Spatial Context

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=8e9KpZyksc#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=8e9KpZyksc) · [Chair](https://openreview.net/forum?id=8e9KpZyksc&noteId=GHykqWl3id) · [Reject](https://openreview.net/forum?id=8e9KpZyksc&noteId=oILeOvZP73)

## What does a better prediction actually establish?

GeST aims to learn spatial context from unordered observations and reuse it across prediction, clustering and annotation. The quantizer discretizes whole profiles into a vocabulary. This is input and target representation, outside the core weight PTQ setting (pp. 3–5 and Appendix A.4). Distinguish queries with a known location and hidden profile from embeddings that already incorporate the central observation (§3.5). Strong results on the latter cannot by themselves validate generation at a missing location.

[2o83](https://openreview.net/forum?id=8e9KpZyksc&noteId=soffZv5YOQ) asks why the assigned sequence represents an order and why Fig. 4 uses paired errors instead of distributional distances. The [answer](https://openreview.net/forum?id=8e9KpZyksc&noteId=uktdRtgWYN) has a stronger case on the second point. A prediction paired with an observation at a particular location can be wrong even when the distribution over locations is exact. A permutation of all predictions illustrates this. The imposed order is an inductive bias. Table 4 provides evidence against a random order in this setting, without establishing any natural ordering of the data.

## Distinguish successful transfer from a repeated fit

[brAb](https://openreview.net/forum?id=8e9KpZyksc&noteId=YDSVrj7vcR) presses for comparisons to graph models, an account of departures from a vision transformer, controls for model size and context, differing resolutions, and robustness to alignment errors. The [architectural answer](https://openreview.net/forum?id=8e9KpZyksc&noteId=J2PDCjZIR8) identifies explicit spatial inputs and a custom attention mask. Its characterization of standard ViT attention as restricted to preceding tokens is unreliable. The [added ablation](https://openreview.net/forum?id=8e9KpZyksc&noteId=yWYzklVkS4) shows correlation falling from 0.29 to 0.23 with constant positional embeddings (Table A.4). Neighbor selection and sequence order can still carry spatial information. The authors acknowledge systematic alignment error remains open.

[B5ci](https://openreview.net/forum?id=8e9KpZyksc&noteId=voB8u0pGqA) worries about prior discretization methods, rare profiles, irregular structures, measurement artifacts, compute, long rollouts and biological validation. The [authors distinguish the token unit](https://openreview.net/forum?id=8e9KpZyksc&noteId=PqhcXMmV8f) and [add SpaGCN](https://openreview.net/forum?id=8e9KpZyksc&noteId=dFjX5GwWr7). The [joint summary](https://openreview.net/forum?id=8e9KpZyksc&noteId=1C4VcqSOkC) adds two platforms. Appendix A.1 and Table A.1 qualify the breadth claim. The new fits use other slices from one dataset and a split within one section from another. Neither establishes that a fixed pretrained model transfers across platforms. The latter uses binned observations, which limits the resolution claim. [Further clarifications](https://openreview.net/forum?id=8e9KpZyksc&noteId=XUpMGh5AwJ) concede missing dynamics. Vocabulary coverage in a projection and a visual example of successive predictions leave subgroup accuracy and error growth uncertain. [B5ci maintains the rating](https://openreview.net/forum?id=8e9KpZyksc&noteId=njD4wNch74) on novelty.

## Read the failure condition

Table 4’s continuous alternative changes the loss and can collapse after clipping, making a correlation undefined (p. 10). This supports the package over that implementation. It leaves attribution to discretization alone open. Likewise §4.4’s retrospective comparison uses an external reference alongside an in-sample section and a selected subset of outcomes. Treat it as agreement on that subset. The [chair](https://openreview.net/forum?id=8e9KpZyksc&noteId=GHykqWl3id) credits the expansion while retaining concerns about originality, cost, scalability and biological validation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [2o83](https://openreview.net/forum?id=8e9KpZyksc&noteId=soffZv5YOQ) | 60 | substantive | Distinguishes the assigned order from a property of the observations. The proposed distributional distances would miss misplaced predictions. |
| [brAb](https://openreview.net/forum?id=8e9KpZyksc&noteId=YDSVrj7vcR) | 60 | substantive | Separates observation resolution and neighborhood quality, eliciting two new tests. The suggested control still preserves some spatial cues. |
| [B5ci](https://openreview.net/forum?id=8e9KpZyksc&noteId=voB8u0pGqA) | 70 | substantive | Identifies specific prior methods and a reason structured data can conceal failure, then restates the novelty concern without addressing the token-unit distinction. |

<!-- checked pages=1-21 reviews=all discussion=all -->
