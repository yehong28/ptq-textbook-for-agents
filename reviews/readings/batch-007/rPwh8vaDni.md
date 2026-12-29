# PipeSearch: Buying Composition Labels Only Where They Change the Pipeline
Coverage | Paper: archived extracted text pp. 1–27 of 27 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=rPwh8vaDni) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=rPwh8vaDni&noteId=aJmEraUYkw)

## When is measuring one more pipeline worth the cost?

[Equations 1–8, pp. 3–5](https://openreview.net/pdf?id=rPwh8vaDni#page=4) treat the cost of learning which compression methods interact as part of choosing a deployment. A configuration specifies a method and a setting. Each ordered pair has a correction to a prediction built from individual results, or a refusal indicating an invalid sequence. PipeSearch compares two solutions. One assigns all missing entries the highest-scoring observed non-refusal correction or zero, whichever ranks higher. The other refuses every missing pair. When the answers differ the algorithm queries the cheapest unseen pair used in either proposed sequence. [Algorithm 1](https://openreview.net/pdf?id=rPwh8vaDni#page=21) also provides a fallback when this set is empty.

[Equation 10](https://openreview.net/pdf?id=rPwh8vaDni#page=5) multiplies the current predictions by the next configuration's individual ratios, adds corrections for every earlier configuration, and rounds the four axes to a grid. Only one configuration per family is allowed. [Equations 17–20](https://openreview.net/pdf?id=rPwh8vaDni#page=6) propagate known refusals and call for checking the complete pipeline after agreement. The real research question is how little one can measure before committing to a costly full build.

## What the experiment actually buys

**Every deployment result here is simulated.** [Appendix A.4, pp. 17–19](https://openreview.net/pdf?id=rPwh8vaDni#page=18) generates pair penalties and refusals. Even the asymmetry uses alphabetical order in its construction. Only 37 of 5,361 non-refused pairs improve any axis. A residual accounting for disagreement with the complete build is written at most once, when search ends. The search never learns from such a residual. [Appendix A.7](https://openreview.net/pdf?id=rPwh8vaDni#page=22) explicitly assigns costs from a parameter table. The ledger charges pair acquisition, excludes the final composite check, and the time constraint is nonbinding in the main tables.

[Equations 21–23](https://openreview.net/pdf?id=rPwh8vaDni#page=23) explain what look like several independent validations. Every task loses the same number of accuracy points because all four share one slope. The Llama result in [Tables 1–3](https://openreview.net/pdf?id=rPwh8vaDni#page=8) can be reconstructed with a retained quality of 0.71. The equations yield 6.24 × (1 + 1.85 × 0.29) ≈ 9.59 perplexity and 69.7 − 22 × 0.29 = 63.32 mean accuracy. The reported 8.79 GB and 2,675 tokens/s also follow from assigned ratios. Memory assumes 52 sequences at 8,192 tokens. [Table 21](https://openreview.net/pdf?id=rPwh8vaDni#page=26) gives the main result at twelve configurations, 20.1% of pair labels and 75.105 versus 367.356 assigned hours, with agreement against complete labelling within this simulator. [Table 9](https://openreview.net/pdf?id=rPwh8vaDni#page=16) separately lists 17.8% for its twelve-configuration run. Keep the table contexts attached.

## Three independent reasons to narrow the claim

- [o88X](https://openreview.net/forum?id=rPwh8vaDni&noteId=HVDIgihKiI) recognizes the value of costly interaction labels and asks whether ordered-pair additivity survives changes in representation. For low-rank factorization followed by channel pruning, the operation must specify whether it prunes the factors or reconstructs a full tensor. A sampled penalty cannot decide which storage format survives. This is a concrete requirement for a real catalogue.
- [Ntf4](https://openreview.net/forum?id=rPwh8vaDni&noteId=PuG3WhPdJY) finds the acquisition idea intelligible once translated into method configurations and evaluation costs. The key requests are actual construction and serving, plus evidence for the distribution of refusals, interactions and costs. [Appendix A.12](https://openreview.net/pdf?id=rPwh8vaDni#page=27) restricts conclusions to the assumed structure.
- [nqxe](https://openreview.net/forum?id=rPwh8vaDni&noteId=V0SbGOYbVj) distinguishes verifying a chosen sequence from certifying that every consistent completion picks it. [Appendix A.5](https://openreview.net/pdf?id=rPwh8vaDni#page=20) acknowledges that a scalar ranking of corrections can disagree with componentwise optimism. The reviewer asks for sufficient conditions or adversarial trials, plus higher-order validation and empirical calibration of the mostly adverse interactions.

[The chair](https://openreview.net/forum?id=rPwh8vaDni&noteId=aS0HjjW3tA) records unanimous rejection and no rebuttal.

## A counterexample to turn into a unit test

Suppose the best fully observed pipeline has quality 0.80. The sole challenger with an unknown pair reaches 0.90 but exceeds a weight-only cap by 0.01 in normalized units if the pair correction is zero. A correction already in the dictionary would save 0.02 memory and cost 0.02 quality. With the stated double weight on quality its utility is 0.02 − 2 × 0.02 = −0.02, so the optimistic rule prefers zero. Both searches select the incumbent. Yet assigning that dictionary correction makes the challenger feasible at 0.88. This constructed case tests the general rule outside the paper's usual penalty draws.

Keep the textbook insight that measuring both orders can be a decision variable. The first real study should measure all orders of a small set of executable triples, fit the pair model without those triples, then compare agreement, actual feasibility and quality regret. That separates errors in deciding when to stop from errors in the composition model itself.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [o88X](https://openreview.net/forum?id=rPwh8vaDni&noteId=HVDIgihKiI) | 60 | mixed | Questions ordered-pair additivity after representation changes. Several complaints concern private terminology. |
| [Ntf4](https://openreview.net/forum?id=rPwh8vaDni&noteId=PuG3WhPdJY) | 60 | mixed | Requests constructing and serving the selected pipelines. The clarity critique alone says little about independent checking. |
| [nqxe](https://openreview.net/forum?id=rPwh8vaDni&noteId=V0SbGOYbVj) | 70 | substantive | Distinguishes testing one candidate from certifying it against all consistent completions and checks the provenance of the simulated measurements. |

<!-- checked pages=1-27 reviews=all discussion=all -->
