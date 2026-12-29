# Binary Hyperbolic Embeddings

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 6 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7QncaLObzi#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=7QncaLObzi) · [Chair](https://openreview.net/forum?id=7QncaLObzi&noteId=Lazw3uGaWy) · [Reject](https://openreview.net/forum?id=7QncaLObzi&noteId=ToKP9EWnUf)

## Label quality versus neighbor identity

The authors want to retain the low-dimensional advantage of hyperbolic representations while reducing search cost. They train a supervised projection on frozen image or video backbones against class prototypes, optionally arranged by hierarchy. Then they shift and uniformly quantize each Poincaré coordinate, using bitwise comparisons weighted by significance (pp. 3–6). No further binary-code training is needed.

Table 1 puts full and 512-bit hyperbolic ImageNet mAP@10 at .613 and .608. All three binary geometries share the 4.71× timing advantage over full Euclidean search. The interesting difference is which learned features remain useful after the same compression. At 64 bits, CIFAR100 mAP@10 is .627 versus .403 for Euclidean features (p. 7). Training targets differ. Equal downstream relevance can also hide a change of neighbor within a class.

## The reviews lead to two distinct corrections

[d3do](https://openreview.net/forum?id=7QncaLObzi&noteId=9QaqT8Gj25) flags the Hamming sign convention and derivation, asks how hierarchy enters and requests broader tests. [The answer](https://openreview.net/forum?id=7QncaLObzi&noteId=L7O4MyjCQn) distinguishes XOR counts from complemented XNOR counts and locates supervision in prototype placement. It adds QuickDraw with a single shared parent, so that experiment tests scale without testing hierarchy. The 2024 archive ends with references on p. 13. The promised additional appendix is absent.

[AY1W](https://openreview.net/forum?id=7QncaLObzi&noteId=su75keRcRq) asks how prototypes and examples can use different curvatures, suggests adaptive precision near the boundary and checks mapping, timing and parity. [The authors reframe](https://openreview.net/forum?id=7QncaLObzi&noteId=9C51rMDhAM) prototype placement as a radius constraint and identify 256 bits as competitive. The updated sweep changes backbone too. Adaptive precision remains an idea.

[5iHW](https://openreview.net/forum?id=7QncaLObzi&noteId=QMbCiNjy4Q) calls for approximation bounds, other geometries, stronger quantization and hashing, larger datasets and matched implementations. [The first reply](https://openreview.net/forum?id=7QncaLObzi&noteId=qovFcwzj3G) explains coordinate conversion and says one approximation branch is never used. It supplies no quantitative ranking guarantee. [The second](https://openreview.net/forum?id=7QncaLObzi&noteId=Lduu3AvG30) adds stronger backbones and hashing, defers codebook design and attributes evaluation to an A6000. The [general reply](https://openreview.net/forum?id=7QncaLObzi&noteId=S353XFoQdU) and answer to AY1W specify single-thread EPYC evaluation. The timing boundary needs reconciliation.

[4fSp](https://openreview.net/forum?id=7QncaLObzi&noteId=UxZ3dqoGjl) challenges the codebook assumptions and asks whether hashing already offers the same outcome. [The reply](https://openreview.net/forum?id=7QncaLObzi&noteId=12ImYJmSnL) concedes an extra shift cost versus direct Hamming search. At 256 bits BiHalf actually leads .7396 to .7297. The [chair](https://openreview.net/forum?id=7QncaLObzi&noteId=Lazw3uGaWy) reports borderline support, unresolved fairness and little differentiation. No reviewer follow-up is archived.

## What the 2025 paper changes

The [later manuscript](https://openreview.net/pdf?id=KmdwGYbMv0#page=4) replaces the piecewise argument with an explicit radial condition, fixes the XOR convention, varies prototype radius and adds FAISS, stronger baselines and the QuickDraw results. The concern about composing bit planes survives. Even with exact integer codes, the product of two sums includes cross-terms omitted in Equation 18. On the three-bit unit-disk grid the query with integer coordinates (3,2) is closer to (4,2) than (2,3) at equal candidate radius. Equation 19's weighted XOR costs 7 and 2 respectively. The later weighting gives 21 and 2. An empirical test should report both retrieval relevance and how frequently codes reverse close decisions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [d3do](https://openreview.net/forum?id=7QncaLObzi&noteId=9QaqT8Gj25) | 70 | substantive | Checks the Hamming convention and locates an omitted approximation in the proof. Correcting the operator leaves the encoding assumption open. |
| [5iHW](https://openreview.net/forum?id=7QncaLObzi&noteId=QMbCiNjy4Q) | 60 | substantive | Ties an approximation question to the two slopes and requests matched implementation and scale controls. No discussion of the new results follows. |
| [AY1W](https://openreview.net/forum?id=7QncaLObzi&noteId=su75keRcRq) | 70 | substantive | Links a curvature inconsistency to prototype placement and proposes nonuniform precision near the boundary. The adaptive design remains untested. |
| [4fSp](https://openreview.net/forum?id=7QncaLObzi&noteId=UxZ3dqoGjl) | 60 | mixed | Asks whether the assumptions hold and what direct hashing costs. The review does not spell out which algebraic step fails. |

<!-- checked pages=1-13 reviews=all discussion=all -->
