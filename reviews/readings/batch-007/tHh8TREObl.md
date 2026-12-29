# Second-Order Delta-Space Saliency: What a Training Run Leaves Behind for Compressing Small Language Models
Coverage | Paper: archived extracted text pp. 1–18 of 18 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 5 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=tHh8TREObl) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=tHh8TREObl&noteId=XZmDLpvK5h)

## The archive contains two research questions

The [PDF, pp. 1–2](https://openreview.net/pdf?id=tHh8TREObl#page=1) has the earlier subtitle *Gradient-Free, Regime-Aware Model Compression from Training Trajectories*. Its aim is to extract curvature diagnostics and a weight ranking from training checkpoints. The forum title above reflects a substantial rewrite. The small-language-model results below come from replies, outside the archived manuscript's seven tables.

For consecutive full-batch, constant-step gradient descent iterates, the second difference equals minus the step size times a segment-averaged Hessian acting on the preceding velocity [§3.2](https://openreview.net/pdf?id=tHh8TREObl#page=3). This gives a directional Rayleigh quotient. A block restriction includes cross-block products [Appendix A.1](https://openreview.net/pdf?id=tHh8TREObl#page=13). Fitting a separate scalar slope per coordinate consequently confounds diagonal and off-diagonal terms. The minibatch bias expression uses a first-order argument and a ratio of expectations. [Table 3, p. 16](https://openreview.net/pdf?id=tHh8TREObl#page=16) gives SGD curvature estimates 20.86 versus 0.75 at stride one and 0.33 versus 0.29 at stride 50. Even the direction being tested changes with stride.

[Sections 3.3–3.7](https://openreview.net/pdf?id=tHh8TREObl#page=4) detect spikes in changes of log-speed, including optional drift of probe representations. The operative pruning statistic multiplies the final weight squared by a weighted sum of squared checkpoint displacements. At unit stride plain SGD and constant rate, the unweighted sum is proportional to summed squared minibatch gradients. Squaring a multi-step displacement introduces cross-time terms. Equating a path average of minibatch outer products to a terminal Hessian diagonal requires further assumptions. Only the simple unweighted score needs weights alone. The richer pipeline records losses, can use probe data and retains per-window vectors.

[Tables 1–2](https://openreview.net/pdf?id=tHh8TREObl#page=8) explain why a rewrite became attractive. MNIST at 98% sparsity favors the proposed ranking 65.6 to 48.1 over magnitude, though dense accuracy is about 97.5. At 90% it trails 93.5 to 95.7, a larger miss than the abstract suggests. Removing regime weights changes little. At 80% sparsity the character LM loses 4.445 nats per character with the raw score versus 3.410 for magnitude and 2.735 with Adam correction. [Appendix B](https://openreview.net/pdf?id=tHh8TREObl#page=14) gives one LM seed, 0.42M prunable weights and stride ten. [Table 4](https://openreview.net/pdf?id=tHh8TREObl#page=17) simulates mixed FP32, INT8 and pruning on MNIST. At nominal 1.7 bits magnitude wins 97.0 to 95.6. These are ideal payload budgets without sparse indexing costs.

## How the reviews changed the experiment

- [1yDj](https://openreview.net/forum?id=tHh8TREObl&noteId=s5WYxtnQwj) checked supplied code and raw outputs and asked for a comparator with the same optimizer-state access, Squisher. Multiplying ten steps of displacement by the final Adam denominator ignores its variation, keeps decoupled decay and targets a smoothed moment. The original HVP comparison also changed data, restored only some parameters and used a checkpoint Hessian. The [reply](https://openreview.net/forum?id=tHh8TREObl&noteId=pDznTDVoUG) reports fixing validation and a 0.997 rank correlation with exact first-moment sums. The original corrected score loses its novelty argument against Squisher. A new sum across stored moments beats the endpoint at global sparsity, with little consistent benefit under uniform layer budgets. That localizes the advantage to allocation across layers.
- [fKwi](https://openreview.net/forum?id=tHh8TREObl&noteId=2d3cDtcRen) requested public checkpoints or a larger model, cheap multi-shot competitors, justification of regime thresholds and evidence for actual quantization. The [direct reply](https://openreview.net/forum?id=tHh8TREObl&noteId=seZ2bji8yN) duplicates the response to 1yDj. The wider discussion addresses public checkpoints and pruning scale. A packed quantization evaluation remains absent.
- [P3kD](https://openreview.net/forum?id=tHh8TREObl&noteId=TKg67dlLEb) asked when the extra history pays for itself, given hand-chosen phases, noisy curvature, small networks and low absolute accuracy at extreme sparsity. The [reply](https://openreview.net/forum?id=tHh8TREObl&noteId=Lk8wbhq3vM) removes regime weighting, concedes magnitude wins on ResNets and recommends using accumulated gradients for a layer budget if calibration data permit stronger within-layer ranking.

The [general response](https://openreview.net/forum?id=tHh8TREObl&noteId=4FjxoLjLpw) introduces two new variants based on stored second moments and decay history. It reports Pythia-410M at 50% sparsity improving 50.3 to 45.8, with the comparison going the other way on 70M. Its two-seed GPT numbers at 70% are 76.3 to 65.6, further to 63.0 with decay weighting. A [third-seed update](https://openreview.net/forum?id=tHh8TREObl&noteId=Fh1TNfW718) followed. Keep the two-seed numbers separate from the 76.6 to 65.2 reported elsewhere in discussion. [P3kD](https://openreview.net/forum?id=tHh8TREObl&noteId=g2snoCk8Pu) explicitly declined reassessment of a substantially changed submission. The [chair](https://openreview.net/forum?id=tHh8TREObl&noteId=Sdq0KaSJjq) encouraged resubmission.

## What survives

The review generated a stronger experiment than another saliency leaderboard. Cross **who chooses layer quotas** with **who chooses weights within a layer**, using exactly the same training records and downstream recovery allowance. Compare one saved final moment, a matched-size running sum and multiple states. Track whether any benefit survives modest fine-tuning. Treat the suggested advantage of history in allocating sparsity as a new hypothesis with author-reported tests, separate from the original claim that detecting training regimes helps compression.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [P3kD](https://openreview.net/forum?id=tHh8TREObl&noteId=TKg67dlLEb) | 70 | substantive | Checks curvature noise against the averaging history and reassesses practical value after reading the revision. |
| [fKwi](https://openreview.net/forum?id=tHh8TREObl&noteId=2d3cDtcRen) | 60 | substantive | Points to cheaper multi-shot competitors and asks whether actual quantization was performed. Larger-scale requests add less evidence. |
| [1yDj](https://openreview.net/forum?id=tHh8TREObl&noteId=s5WYxtnQwj) | 80 | substantive | Reports checking code and outputs and matches optimizer-state access to a specific competing estimator. A direct implementation audit. |

<!-- checked pages=1-18 reviews=all discussion=all -->
