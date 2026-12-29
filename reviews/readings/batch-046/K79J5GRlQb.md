# Expectation Curvature — Beyond the Hessian in Non-Smooth Loss Landscapes

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix C in the revised manuscript | Reviews: 3/3 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · K79J5GRlQb](https://openreview.net/pdf?id=K79J5GRlQb) · [Reject](https://openreview.net/forum?id=K79J5GRlQb&noteId=19QtMcooK6)

## A minority reviewer asks for the experiment before the optimizer

[Figure 2 and Equation 1](https://openreview.net/pdf?id=K79J5GRlQb#page=2) compare squared gradient changes at λ and 2λ using the same batch and direction. A locally smooth linear gradient gives exponent two. Smaller finite-scale exponents motivate a model of many activation boundaries. [Theorem 1](https://openreview.net/pdf?id=K79J5GRlQb#page=4) uses locally uniform near-threshold preactivations and independent centered jumps to bound variation by a matrix R acting on absolute displacements. [Theorems 4–5](https://openreview.net/pdf?id=K79J5GRlQb#page=5) approximate that matrix diagonally, fold random changes to form a positive expected contribution proportional to displacement to the power 3/2, and minimize a separable surrogate. [Alice](https://openreview.net/pdf?id=K79J5GRlQb#page=15) estimates quantities with three gradient evaluations, bounds steps and adds acceleration. [Page 9](https://openreview.net/pdf?id=K79J5GRlQb#page=9) leaves compression for future study.

## Why the 8, 6 and 2 did not average out

- [6p5j, 8](https://openreview.net/forum?id=K79J5GRlQb&noteId=Et3LTQG8LG) likes the derivation but asks about the floor, off-diagonal terms, activation and batch sensitivity, a pruning experiment, and a cleaner diagnostic endpoint. Validation gains combine training speed and generalization. [The response](https://openreview.net/forum?id=K79J5GRlQb&noteId=bxVLkj9WAA) argues that the floor is a bounding device, offers batch scaling arguments and keeps pruning outside scope. A radius sweep with fixed weights and different activation functions would still help establish what the probe measures.
- [VJSB, 6](https://openreview.net/forum?id=K79J5GRlQb&noteId=2cFiTtGvCR) asks for layer dependence, clearer notation and relation to geometry-based methods. [The reply](https://openreview.net/forum?id=K79J5GRlQb&noteId=ooarpFWeyh) points to the exponent comparison and gives an explanation based on downstream nonlinearities and residual pathways. The [acknowledgement](https://openreview.net/forum?id=K79J5GRlQb&noteId=p3K49GZnnT) confirms receipt. Changing architecture and dataset together cannot isolate the residual pathway.
- [c4Hs, 2](https://openreview.net/forum?id=K79J5GRlQb&noteId=pdabSdIk6y) challenges both the assumptions and the chain from bound to intervention. What is random, how local is the approximation, why does an expectation become a deterministic bound and how would final accuracy reveal prediction quality? [Part one](https://openreview.net/forum?id=K79J5GRlQb&noteId=MMmIcLtYOk) clarifies the exponent estimate and cites the cost of fitting the full matrix. [Part two](https://openreview.net/forum?id=K79J5GRlQb&noteId=1cVtXaBl5h) defends the special acceleration fraction. The [follow-up](https://openreview.net/forum?id=K79J5GRlQb&noteId=UlGfQnHaUX) sets priorities. Show evidence for diagonal dominance and test with versus without the extra term before introducing momentum. It also identifies the difference between a layer-depth trend and an exceptional final layer. [The final reply](https://openreview.net/forum?id=K79J5GRlQb&noteId=iB1ZvH8K2Z) properly narrows the latter, documents the toy construction and defends the term as a surrogate. It does not measure the approximation.

The [chair](https://openreview.net/forum?id=K79J5GRlQb&noteId=DgCZ89Zueh) retains the control objection. The authors disclose ChatGPT editing and formatting on [pp. 10](https://openreview.net/pdf?id=K79J5GRlQb#page=10) and [13](https://openreview.net/pdf?id=K79J5GRlQb#page=13). The chair speculates about its impact on exposition. That speculation provides no evidence on whether reviewers used AI.

## How to make the requested test cheap

Inspect Equation 3 on a block with equal absolute preactivation derivatives across coordinates. Every entry contributed by that unit has equal magnitude. The diagonal's cubic form alone implies no dominance over the sum of the other entries. Sample modest blocks and compare observed gradient second moments for single-coordinate versus simultaneous displacements. Then freeze the model, fit the competing upper models on one set of directions and evaluate on held-out directions across radii. Match batch and dropout state. For an expectation bound, compare conditional averages with uncertainty and how loose the bounds are. For predictive utility, separately compare rankings of realized loss changes. A deliberately loose bound can pass one test and fail the other.

Only then vary acceleration and step limits. [Table 3](https://openreview.net/pdf?id=K79J5GRlQb#page=9) shifts median perplexity from 43.2 to 33.6 for the new term by relaxing the cap alone. At that larger cap, absolute Hessian reaches 32.5. An optimizer comparison cannot attribute such changes to the proposed density.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 6p5j](https://openreview.net/forum?id=K79J5GRlQb&noteId=Et3LTQG8LG) | 60 | substantive | Questions the fitness of validation loss as a diagnostic and asks for a pruning test despite a high score. Accepts the derivation without testing the diagonal assumption. |
| [Reviewer VJSB](https://openreview.net/forum?id=K79J5GRlQb&noteId=2cFiTtGvCR) | 60 | mixed | Links the depth story to model comparisons and follows up after edits. Does not distinguish the final-layer exception from the stronger gradient across depth. |
| [Reviewer c4Hs](https://openreview.net/forum?id=K79J5GRlQb&noteId=pdabSdIk6y) | 80 | substantive | Returns to inspect the revised claim, isolates the final-layer exception and proposes testing the additional term before momentum. Its prediction test should distinguish expected bounds from point forecasts. |

<!-- checked pages=1-16 reviews=all discussion=all -->
