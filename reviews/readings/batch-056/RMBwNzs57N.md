# Symbolic autoencoding | Check whether the control moves with the treatment

[Submission](https://openreview.net/pdf?id=RMBwNzs57N#page=1) · [Rejected](https://openreview.net/forum?id=RMBwNzs57N&noteId=SOzLSvxF84) · 30 extracted pages

Two transducers [learn paired translations and unpaired round trips](https://openreview.net/pdf?id=RMBwNzs57N#page=8). Keep forward symbols and stopping discrete, send gradients through soft token probabilities and the product of prior probabilities of continuing. [Equation 19](https://openreview.net/pdf?id=RMBwNzs57N#page=14) needs conditional survival probabilities to be exact. For autoregressive generation a product evaluated on one sampled history is a surrogate. After a guaranteed first symbol A or B with equal probability, if only A ends at step two, survival to step three averages ½ but the path product is zero or one.

[vYPY](https://openreview.net/forum?id=RMBwNzs57N&noteId=w54nr05VFT) supplies antecedents and asks what makes the code interpretable. [fHTj](https://openreview.net/forum?id=RMBwNzs57N&noteId=WngjklLo8d) isolates a possible new component, the stopping gradient, and requests the missing collapse measurement. VQ gets [zero exact unsupervised CFQ reconstruction](https://openreview.net/pdf?id=RMBwNzs57N#page=10) yet [96% exact forward prediction](https://openreview.net/pdf?id=RMBwNzs57N#page=28) at 8% paired data with joint training. These are different objectives. [88T4](https://openreview.net/forum?id=RMBwNzs57N&noteId=lZUqrz5Nyf) worries about stochastic errors. Report early-stop rate, suffix utilization under truncation and free-run exact match, with and without the mask gradient at equal cost.

[H3MJ](https://openreview.net/forum?id=RMBwNzs57N&noteId=ynqLTeLLWU) asks why the supervised control moves. PCFG at 8% shows 0.11 supervised vs 0.73 joint [softmax](https://openreview.net/pdf?id=RMBwNzs57N#page=20), 0.08 vs 0.57 [Gumbel](https://openreview.net/pdf?id=RMBwNzs57N#page=24), 0.86 vs 0.59 [VQ](https://openreview.net/pdf?id=RMBwNzs57N#page=28). A different supervised head could legitimately change the control. Even the supposedly invariant T5 row changes from 0.61 to 0.02. Reconcile the run IDs and compare with back-translation using the same unlabeled pool, charging [roughly ten supervised passes per SCAN reconstruction](https://openreview.net/pdf?id=RMBwNzs57N#page=15). The [revision summary](https://openreview.net/forum?id=RMBwNzs57N&noteId=RM7oZJGKT3) lists explanations. The [chair](https://openreview.net/forum?id=RMBwNzs57N&noteId=tkEj1ARQUO) reports more detailed responses and a compositional rationale, whereas Appendix A.3 explicitly chooses in-distribution tests.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vYPY](https://openreview.net/forum?id=RMBwNzs57N&noteId=w54nr05VFT) | 70 | substantive | Separates common bottleneck precedent from estimator changes and operationalizes interpretability. No test of the stopping mechanism. |
| [88T4](https://openreview.net/forum?id=RMBwNzs57N&noteId=lZUqrz5Nyf) | 50 | mixed | Identifies exact-sequence sensitivity to noise but largely repeats limitations without separating decoding and training. |
| [fHTj](https://openreview.net/forum?id=RMBwNzs57N&noteId=WngjklLo8d) | 80 | substantive | Independently contrasts divergent CFQ results, locates the potentially portable stopping contribution and reconstructs both directions. Some edits describe earlier text. |
| [H3MJ](https://openreview.net/forum?id=RMBwNzs57N&noteId=ynqLTeLLWU) | 80 | substantive | Follows the moving supervised curves into the supervised likelihood and asks for an equal-data estimator. The scope criticism undercounts controlled semantic parsing. |

<!-- checked pages=1-30 reviews=all discussion=all -->
