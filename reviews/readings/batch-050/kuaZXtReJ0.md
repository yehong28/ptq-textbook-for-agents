# Self-Organizing Resonant Network

Coverage | Paper: pp. 1–33, all extracted text including references, with noisy figure OCR and an incomplete Eq. 4 on p. 4. The utility rule is repeated on pp. 22 and 32 | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · kuaZXtReJ0](https://openreview.net/pdf?id=kuaZXtReJ0) · [Reject](https://openreview.net/forum?id=kuaZXtReJ0&noteId=dUGvHxRpyO)

## Can the proposed mechanism change the measured output?

The authors separate representation learning from lifelong adaptation. On frozen DINOv2 features, an input far enough from its closest prototype creates another. Other inputs move several neighbors by distance-weighted amounts. Usage controls deletion [§§3.1–3.3](https://openreview.net/pdf?id=kuaZXtReJ0#page=3). A separate matrix C learns associations between successive sets of winners, decaying the incoming weights of active rows [Eq. 5](https://openreview.net/pdf?id=kuaZXtReJ0#page=5). This is a continual learning application of vector quantization, with no direct low-bit deployment result.

The first replication check costs almost nothing. [Table 4, p. 9](https://openreview.net/pdf?id=kuaZXtReJ0#page=9) reports 92.1% accuracy on Split CIFAR-10 versus 78.5% after removing decay from C. But [Algorithm 1](https://openreview.net/pdf?id=kuaZXtReJ0#page=32) uses distances, novelty and utility to update prototypes. It writes C without using C to change those decisions. [Algorithm 2](https://openreview.net/pdf?id=kuaZXtReJ0#page=33) trains label averages on nearest prototypes and sums them at inference. Neither the classification vote nor the winner rule reads C. Prediction and pattern completion in §3.4.2 are separate procedures. On the written algorithms, holding the example order and neighbor search fixed, zeroing C should preserve every predicted class. Before interpreting the ablation, ask for a trace of the first divergent example and the missing dependence, if any.

## What the four reports ask

- [LrGA](https://openreview.net/forum?id=kuaZXtReJ0&noteId=WVRXVHuk6M) wants a common frozen encoder, contemporary feature-based alternatives such as FeTrIL and FeCAM, and an account of partial tuning. [§4.1, p. 7](https://openreview.net/pdf?id=kuaZXtReJ0#page=7) explicitly gives backpropagation baselines end-to-end networks such as ResNet-18. Table 4's 53.8% after joint adaptation explains the choice to freeze but does little to isolate the classifier.
- [DasP](https://openreview.net/forum?id=kuaZXtReJ0&noteId=5IwxhzJxwr) asks for crossed encoders and learning rules, uncertainty on close differences, nonstationary theory and measurements independent of task boundaries. [Appendix D, pp. 29–30](https://openreview.net/pdf?id=kuaZXtReJ0#page=29) varies five task orders on one benchmark and plots performance by task. This is useful order sensitivity, leaving online prediction before each update and general seed uncertainty open.
- [ZQ9h](https://openreview.net/forum?id=kuaZXtReJ0&noteId=ICdHe9ZMaW) favors the proposal while raising the same fairness concern and comparing dataset-dependent settings across Tables 5–8. [Appendix C.4](https://openreview.net/pdf?id=kuaZXtReJ0#page=28) sweeps two parameters one at a time on Split CIFAR-100. A locked configuration evaluated on a shifted stream tests the claimed autonomy more directly.
- [8Gek](https://openreview.net/forum?id=kuaZXtReJ0&noteId=qNkXblweeH) asks what a linear classifier already solves on task one, whether preprocessing changes, which labels the grid search could see and whether baselines received equal tuning. [Appendix C](https://openreview.net/pdf?id=kuaZXtReJ0#page=24) mentions validation for each benchmark and [p. 26](https://openreview.net/pdf?id=kuaZXtReJ0#page=26) explicitly reports baseline searches. The chronological cutoff remains unspecified. Future leakage and use of defaults are concerns, not established findings.

The [chair](https://openreview.net/forum?id=kuaZXtReJ0&noteId=36RrsQSKyl) records no rebuttal. [Table 3](https://openreview.net/pdf?id=kuaZXtReJ0#page=8) also shows why efficiency requires a denominator. SORN adds only 7 MB versus replay's 24 MB but totals 92 versus 69 MB including the encoder.

## Transfer

Trace the proposed variable all the way to the metric before buying more controls. Also check proofs against the actual update. [Appendix B](https://openreview.net/pdf?id=kuaZXtReJ0#page=22) assumes fixed activation probabilities even as the population changes, and [p. 24](https://openreview.net/pdf?id=kuaZXtReJ0#page=24) equates moving several neighbors to differentiating the minimum distance, whose gradient at a unique nearest neighbor leaves the others untouched. The fixed-point guarantee on p. 5 becomes a heuristic in [A.7](https://openreview.net/pdf?id=kuaZXtReJ0#page=18). With two units, zero diagonal, positive symmetric off-diagonal and one winner, synchronous updates alternate forever. [Appendix E](https://openreview.net/pdf?id=kuaZXtReJ0#page=31) discloses manuscript language polishing only.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer LrGA](https://openreview.net/forum?id=kuaZXtReJ0&noteId=WVRXVHuk6M) | 60 | substantive | Names relevant same-feature alternatives and a partial-tuning control. Joint tuning is already explored. |
| [Reviewer DasP](https://openreview.net/forum?id=kuaZXtReJ0&noteId=5IwxhzJxwr) | 70 | substantive | Separates the stationarity and task-boundary assumptions and requests matched inputs. The order study addresses part of the uncertainty concern. |
| [Reviewer ZQ9h](https://openreview.net/forum?id=kuaZXtReJ0&noteId=ICdHe9ZMaW) | 60 | mixed | Cross-checks benchmark settings and asks for transfer. The formal convergence endorsement overlooks explicit qualifications. |
| [Reviewer 8Gek](https://openreview.net/forum?id=kuaZXtReJ0&noteId=qNkXblweeH) | 70 | substantive | Proposes a cheap separability control and asks exactly when validation took place. The suspicion of default-only baselines conflicts with Appendix C. |

<!-- checked pages=1-33 reviews=all discussion=all -->
