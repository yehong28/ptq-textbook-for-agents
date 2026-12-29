# Non-Commutative Spectral Geometry for Adaptive Quantum-Classical Drug-Target Interaction Prediction

Coverage | Paper: pp. 1–12, all extracted text including references. Figures are represented by extracted captions and accompanying prose | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · kvCKoKfqTd](https://openreview.net/pdf?id=kvCKoKfqTd) · [Reject](https://openreview.net/forum?id=kvCKoKfqTd&noteId=7X2ghLX0We)

## Can the test exercise the stated assumption?

The authors seek an account of transfer under a change of distribution, connecting several geometric formulations to one claimed predictor. [Section 3, p. 3](https://openreview.net/pdf?id=kvCKoKfqTd#page=3) stipulates different source and target distributions with a shared labeling function. [Section 6.1, p. 9](https://openreview.net/pdf?id=kvCKoKfqTd#page=9) forms those domains by a 60/40 random partition, then reserves one quarter of the second partition for testing. Two finite samples will have different empirical measures even if drawn from the same population. This protocol does not establish the population shift the theory is meant to address. Withholding labels is a separate intervention.

A second gap is observable without judging the most advanced mathematics. [Equations 5–7, p. 4](https://openreview.net/pdf?id=kvCKoKfqTd#page=4), [9–11, p. 6](https://openreview.net/pdf?id=kvCKoKfqTd#page=6) and [18–19, p. 8](https://openreview.net/pdf?id=kvCKoKfqTd#page=8) offer different descriptions of an objective and its optimization. [Figure 2's caption and §6.4, p. 10](https://openreview.net/pdf?id=kvCKoKfqTd#page=10) instead identify a combination of GCN, Mamba and adaptation, and discuss changing modules. No correspondence between a term in those equations and a reported ablation establishes that the geometric mechanism produced the difference. The all-baseline superiority claim in §6.3 conflicts even with the statement a few lines later that MolTrans has higher Human AUC.

## Which criticism earns its weight?

[Reviewer 24YN](https://openreview.net/forum?id=kvCKoKfqTd&noteId=4dRGXWCf5x) distinguishes general definitions from a model contribution. The motivation discounts graphs' ability to represent non-Euclidean relations, edge information and global structure without addressing alternatives that already do so. This undermines both the claimed need for a new framework and the baseline selection. The reviewer also asks what the mathematical objects mean for the application.

[Reviewer Nid2](https://openreview.net/forum?id=kvCKoKfqTd&noteId=DuujEKg9OG) finds the sketches accessible and welcomes the code link, but points to missing prior work on unsupervised domain adaptation, including an existing domain-specific example. The most helpful question is which choice of loss or architecture would change if the theory were removed. Accessibility and code availability alone cannot answer it.

[Reviewer a3Yy](https://openreview.net/forum?id=kvCKoKfqTd&noteId=krK8lMNpCb) catches the random split, questions whether competing methods got equal access to unlabeled data, and distinguishes beating ordinary predictors from beating other adaptation methods. The review also flags a generic diagram, missing references, the unexplained augmentation ablation and proof obligations left as instructions in [Theorem 3.4](https://openreview.net/pdf?id=kvCKoKfqTd#page=5). A particularly cheap consistency check concerns Theorem 4.3. If the proposed objective itself is the autonomous Hamiltonian, its derivative along the displayed flow is a gradient paired with its skew rotation, hence zero. The paper needs to identify where descent occurs. This objection is specific to that flow and does not address a separate time-dependent algorithm.

[Reviewer geQy](https://openreview.net/forum?id=kvCKoKfqTd&noteId=yL4HTIxTw2) credits the formal connections while asking for cost, numerical stability and evidence that the small reported gains justify the machinery. Whether the machinery ran at all logically precedes a complexity comparison. The [chair](https://openreview.net/forum?id=kvCKoKfqTd&noteId=r3VAl0FYDM) cites insufficient context, weak experimental presentation and missing variability, and confirms that there was no rebuttal. The paper was rejected. Unanswered questions remain open, with no basis to infer why the authors stayed silent.

## Transfer to compression research

Before celebrating shift robustness, draw two axes on the evaluation plan. Vary actual distribution shift separately from extra calibration access. Cross both with an intervention on the claimed mechanism at fixed backbone and compute. If gains track extra data alone, retain that empirical finding and narrow the claim. More precise error bars on a random split cannot resolve which distribution change the method handles.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 24YN](https://openreview.net/forum?id=kvCKoKfqTd&noteId=4dRGXWCf5x) | 60 | substantive | Locates a faulty premise about graph models and asks how the formal objects enter the model. Does not check a theorem directly. |
| [Reviewer Nid2](https://openreview.net/forum?id=kvCKoKfqTd&noteId=DuujEKg9OG) | 60 | substantive | Supplies relevant adaptation precedent and asks which design choice follows from theory. Treats proof sketches favorably without checking completeness. |
| [Reviewer a3Yy](https://openreview.net/forum?id=kvCKoKfqTd&noteId=krK8lMNpCb) | 80 | substantive | Independently checks conservation against minimization and the split against the formal assumptions. Baseline access remains a question, not an established disparity. |
| [Reviewer geQy](https://openreview.net/forum?id=kvCKoKfqTd&noteId=yL4HTIxTw2) | 50 | mixed | Asks about cost and numerical stability relative to small gains. Credits the theoretical foundation without resolving which calculations occurred. |

<!-- checked pages=1-12 reviews=all discussion=all -->
