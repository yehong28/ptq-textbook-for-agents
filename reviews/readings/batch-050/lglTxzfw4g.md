# Forge — Foundational Optimization Representations from Graph Embeddings

Coverage | Paper: pp. 1–22, all extracted text including references, covering figure captions and reported values | Reviews: 4/4 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · lglTxzfw4g](https://openreview.net/pdf?id=lglTxzfw4g) · [Reject](https://openreview.net/forum?id=lglTxzfw4g&noteId=fY5jjLj0o3)

## What does an ablation actually remove?

FORGE pretrains on variable–constraint graphs without solver labels. Two GraphSAGE layers produce node embeddings, a learned codebook discretizes them, and decoders try to reconstruct node attributes and connectivity. Code counts form the global representation [§3](https://openreview.net/pdf?id=lglTxzfw4g#page=4). Separate supervised heads then use timeout solutions to predict an objective constraint or five feasible solutions to guide search [§5](https://openreview.net/pdf?id=lglTxzfw4g#page=6). The no-label claim belongs to pretraining.

On 1,050 held-out instances, code frequencies achieve 0.843 normalized mutual information against domain and difficulty labels, versus 0.087 for mean pooling and 0.790 for label propagation [Figure 2](https://openreview.net/pdf?id=lglTxzfw4g#page=5). The same two layers feed the first two summaries. The comparison changes both discretization and pooling. Moreover, the [example histogram](https://openreview.net/pdf?id=lglTxzfw4g#page=15) sums to the node count. Size alone can separate some categories. A useful check is raw counts versus normalized counts, a size-only baseline and a continuous distribution summary, with the same pretrained encoder. Also reconcile the 5,000 codes of dimension 1,024 with the stated 3.25M parameters. An independently parameterized dense codebook alone would store 5.12M entries.

## A score split with an unusually clear follow-up

- [VZ9M](https://openreview.net/forum?id=lglTxzfw4g&noteId=yOBPXETXgd), scoring 2, challenges the foundation label, different test populations, missing Apollo comparison, feature padding, attribution to VQ, data scale and adaptation burden. [The authors](https://openreview.net/forum?id=lglTxzfw4g&noteId=iAlsgp1n8b) clarify padding and intended reuse. Their 33% prediction-error penalty removes pretraining, leaving the role of quantization unresolved. [The reviewer](https://openreview.net/forum?id=lglTxzfw4g&noteId=bspgZPX5cW) accepts the terminology explanation, checks Figures 5A and 6A against one another and identifies the evidence needed to move the score. [The last reply](https://openreview.net/forum?id=lglTxzfw4g&noteId=xlGsfheZJr) explains that PS-Gurobi modifies constraints and the original competitor split is unavailable. Neither explains away comparing 18.63% on 400 problem types with 20.14% on 157. Apollo remains promised. The PS-Gurobi augmentation keeps FORGE fixed but [A.8](https://openreview.net/pdf?id=lglTxzfw4g#page=20) reports retraining the host, an important qualification to the reply.
- [gCtA](https://openreview.net/forum?id=lglTxzfw4g&noteId=vCFwN91Vxh), scoring 8, wants actual limitations, loss notation and adaptation expense. [The authors](https://openreview.net/forum?id=lglTxzfw4g&noteId=4lfRzbXckq) report roughly three hours and subsecond embedding on CPU, name transfer overhead and code collapse, and leave the direct cost comparison open. Training labels for 450 instances alone allow up to 15 solver-hours at 120 seconds each.
- [pUdN](https://openreview.net/forum?id=lglTxzfw4g&noteId=krYP1auzbo) asks about histogram collisions, code meaning, alternative pseudo-cuts, perturbation, online use and task coverage. [The reply](https://openreview.net/forum?id=lglTxzfw4g&noteId=6qegH2sg6A) points out the graph context encoded before counting. This cannot distinguish all graphs with identical local statistics. Random extra inputs partly help [Figure 12](https://openreview.net/pdf?id=lglTxzfw4g#page=20). That controls added capacity in the augmentation experiment, leaving a competing cut policy and dynamic integration untested.
- [DQAb](https://openreview.net/forum?id=lglTxzfw4g&noteId=ZAtysL72k9) asks for semantic interpretation, 100k-variable scale, transfer past MIP, portability and overfitting. [The response](https://openreview.net/forum?id=lglTxzfw4g&noteId=uRsobT3d9s) reports a randomized inference check. No accuracy, scaling curve or second solver appears. Vertex cover is held out of fine-tuning but belongs to the expanded pretraining collection by domain [pp. 4–6](https://openreview.net/pdf?id=lglTxzfw4g#page=4).

The [chair](https://openreview.net/forum?id=lglTxzfw4g&noteId=ftLEhQ5T9d) retains scope and experimental fairness concerns. Only VZ9M followed up.

## Transfer

First verify the evaluation problem stayed the same. The paper explicitly allows an invalid pseudo-cut [pp. 6–7](https://openreview.net/pdf?id=lglTxzfw4g#page=6), while the final reply calls cuts valid. With a positive minimization LP bound, a time-limited incumbent can exceed the true optimum. Dividing it by that bound can overstate the ratio, despite the claimed conservative direction. Report how often the cut excludes the original optimum and evaluate every incumbent against the original problem. Search hints allow a separate test without changing the feasible region.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer VZ9M](https://openreview.net/forum?id=lglTxzfw4g&noteId=yOBPXETXgd) | 80 | substantive | Cross-checks figure scales, concedes terminology and specifies the remaining score-changing test. Model size alone is weak evidence against transfer. |
| [Reviewer gCtA](https://openreview.net/forum?id=lglTxzfw4g&noteId=vCFwN91Vxh) | 60 | mixed | Asks a useful adoption-cost question. Strong endorsement does not engage with the test-set mismatch. |
| [Reviewer pUdN](https://openreview.net/forum?id=lglTxzfw4g&noteId=krYP1auzbo) | 70 | substantive | Separates collisions from pooling and asks for a competing intervention and token perturbation. Faster convergence after a new constraint is not assured. |
| [Reviewer DQAb](https://openreview.net/forum?id=lglTxzfw4g&noteId=ZAtysL72k9) | 60 | mixed | Specifies a scale and asks how the representation transfers to other solvers. Several requests restate acknowledged limitations. |

<!-- checked pages=1-22 reviews=all discussion=all -->
