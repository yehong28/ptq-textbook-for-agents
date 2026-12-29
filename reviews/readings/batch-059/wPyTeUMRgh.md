# SEAL: SEmantic-Augmented Imitation Learning via Language Model
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=wPyTeUMRgh) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=wPyTeUMRgh&noteId=sex5xwvtdq)

## Scope and intent

Vector quantization here assigns demonstration states to discrete subgoals. The paper offers no evidence about compression of language model weights, activations or caches. Its relevance to PTQ is methodological. How would one establish that a discrete code represents what its designer thinks it represents?

The authors want hierarchical imitation from unsegmented expert trajectories without a human annotating each step or a language model planning online. In [§4.1](https://openreview.net/pdf?id=wPyTeUMRgh#page=4), GPT-4o supplies the subgoal vocabulary and binary judgments about each state. A classifier imitates those labels while another encoder selects the nearest one-hot vector from the same codebook. [Equations 4–8](https://openreview.net/pdf?id=wPyTeUMRgh#page=5) weight branches according to success in additional environment rollouts and emphasize actions just before a predicted subgoal changes. [Algorithm 1](https://openreview.net/pdf?id=wPyTeUMRgh#page=7) trains on weighted branch losses. Evaluating a policy at an averaged code, as suggested by Eq. 4, can differ from averaging two policy losses. Clarify which is used at test time, and count validation episodes alongside demonstrations.

[Table 1](https://openreview.net/pdf?id=wPyTeUMRgh#page=8) reports five-seed success on two fully observed grid tasks. With 200 three-object demonstrations the full model reaches 0.29, below supervised-only SEAL-L at 0.39 and Thought Cloning at 0.44. At 400 the numbers are 0.85, 0.83 and 0.62. [Table 3](https://openreview.net/pdf?id=wPyTeUMRgh#page=9) offers a stronger case for the dual encoder on five objects at 500 demonstrations, 0.42 versus 0.25. In [Table 4](https://openreview.net/pdf?id=wPyTeUMRgh#page=10), changing collection order drops full-model performance from 0.85 to 0.08–0.14 despite few-shot exposure. Broad claims of sample efficiency or compositional transfer need qualification.

## What the reviewers tested

[Db38, 6](https://openreview.net/forum?id=wPyTeUMRgh&noteId=88M1PmC4pQ) favored automatic labeling and highlighted dependence on the language model and the need for more complex or continuous environments. Label quality can be tested immediately in these grids. [Appendix A](https://openreview.net/pdf?id=wPyTeUMRgh#page=16) exposes pickup flags and coordinates and removes walls, enabling deterministic labels and controlled noise without changing the environment.

[6UAj, 3](https://openreview.net/forum?id=wPyTeUMRgh&noteId=STbxBUb2o5) asked why language supervision, each loss and each baseline are needed, requested human abstract descriptions and simpler grounding comparators, and challenged alignment between supervised and unsupervised codes. [Appendix B](https://openreview.net/pdf?id=wPyTeUMRgh#page=17) does provide examples and [§4.3](https://openreview.net/pdf?id=wPyTeUMRgh#page=6) defines boundaries by code changes. The deeper alignment objection survives. A shared set of one-hot vectors leaves the unsupervised encoder free to associate each index with a different skill. Shared downstream training can encourage consistency, but aggregate success scores cannot diagnose a permutation. Compare agreement before and after matching indices on a separate labeled set.

[S24f, 5](https://openreview.net/forum?id=wPyTeUMRgh&noteId=E5X54ojXYP) requested a VQ ablation, codebook sensitivity, more realistic prompts and tests on indistinguishable objects or continuous control, plus data-efficient baselines. SEAL-L already removes the unsupervised branch, experiments extend beyond three objects and the language plan supplies K. A continuous second branch with the same parameter count would isolate discretization. Figure 3 varies K in the unsupervised baselines, leaving SEAL's own sensitivity open.

[ZZWW, 3](https://openreview.net/forum?id=wPyTeUMRgh&noteId=0fPd1Hu4na) separated generating plans and skill libraries from actually guiding behavior. The reviewer suggested direct model-generated codes and asked how the system handles multimodal observations, uncertain plans and partial observability. The policy explicitly conditions on codes in Eq. 5, in addition to receiving transition weights. Their relative contributions remain unresolved. The [chair](https://openreview.net/forum?id=wPyTeUMRgh&noteId=h51I2MfcTw) emphasized motivation and the need for the language model. No author reply was submitted.

## Textbook consequence

Audit the inputs to the claimed automatic labeler. [The supplied prompt](https://openreview.net/pdf?id=wPyTeUMRgh#page=18) includes a next coordinate, gives explicit action prerequisites and asks for a joint vector despite the separate binary queries described in the method. Compare current-state-only labels, rule labels and language labels at the same cost. Independently switch policy conditioning and transition weighting on and off. Resolve Eq. 7 first. Distinct one-hot vectors have squared distance two, so the exponential in Eq. 6 gives e² where Eq. 7 says e. A weighted code mixture need not be one-hot at all. A claimed advantage from semantic structure may instead come from how heavily the loss emphasizes rare transitions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Db38](https://openreview.net/forum?id=wPyTeUMRgh&noteId=88M1PmC4pQ) | 50 | mixed | Flags label quality and continuous control. Gives no way of measuring the label errors or isolating the second branch. |
| [6UAj](https://openreview.net/forum?id=wPyTeUMRgh&noteId=STbxBUb2o5) | 70 | substantive | Identifies the alignment problem in averaging independently learned codes. Prompt and transition examples already appear in the submission. |
| [S24f](https://openreview.net/forum?id=wPyTeUMRgh&noteId=E5X54ojXYP) | 60 | mixed | Offers an informative similar-object stress test. Misses the supervised-only branch and experiments beyond three objects. |
| [ZZWW](https://openreview.net/forum?id=wPyTeUMRgh&noteId=0fPd1Hu4na) | 70 | substantive | Separates plan generation from policy guidance and asks about replanning when observations change. Understates explicit policy conditioning. |

<!-- checked pages=1-19 reviews=all discussion=all -->
