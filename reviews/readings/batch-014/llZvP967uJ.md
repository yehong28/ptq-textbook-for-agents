# Structurally Aware Post-Training Quantization of Fourier Neural Operators

Coverage | Paper: pp. 1–17, all extracted text including references and appendices A–G. Later revision results come from the replies | Reviews: 3/3 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · llZvP967uJ](https://openreview.net/pdf?id=llZvP967uJ) · [Reject](https://openreview.net/forum?id=llZvP967uJ&noteId=wEDl875wL7)

## Make a structural prior and a measurement disagree

The authors want to store pretrained Fourier neural operators compactly. Each spectral weight acts on a single input mode. [Equation 1, p. 4](https://openreview.net/pdf?id=llZvP967uJ#page=4) separates a linear layer's squared output perturbation by mode and, under a rounding-noise model, weights distortion by input energy. [Equation 2, p. 6](https://openreview.net/pdf?id=llZvP967uJ#page=6) turns that proxy into a reverse water-filling allocation, with a greedy discrete solver allowing pruning or two through eight bits. Frequency separation holds locally. Nonlinearities mix modes downstream, and the assumed distortion curve ignores rising weight variance.

The primary advantage over uniform precision is substantial. [Table 1, p. 7](https://openreview.net/pdf?id=llZvP967uJ#page=7) gives median relative error divided by FP32 error of 42.8 versus 1.23 on width-32 Darcy at two bits. The 1,440 comparisons reuse 20 checkpoints. [Appendix G, p. 17](https://openreview.net/pdf?id=llZvP967uJ#page=17) reserves the held-out Darcy result for three and four bits with a two-bit floor. That test excludes the main low-bit pruning claim. A fixed inverse fourth-power prior recovers at least 90% of measured allocation's advantage in 317 of 320 comparisons on the original smooth spectra.

## Three questions that changed the experiment

* [QdhW](https://openreview.net/forum?id=llZvP967uJ&noteId=M11qv5Xsqv) liked the ablations but asked for a power law **fitted on the same calibration samples**, a non-monotone spectrum, prior allocation comparisons and a check of the 32 versus 128 sample discrepancy. [The response](https://openreview.net/forum?id=llZvP967uJ&noteId=hZ0hqxBNim) acknowledges a script discrepancy. Seven of eight turbulence checkpoints used 32 inputs and the others used 128. Three disjoint subsets suggest little change down to eight inputs except for the smallest turbulence network. On the original width-32 models fitted and measured errors are within about 3% on geometric average by group and budget. On new multiscale and anisotropic Darcy models, at two bits the fixed prior has 28% and 63% higher error, while the fitted prior has only 5% and 19% higher error. The difference isolates the value of detailed shape beyond fitting a decay rate. [QdhW maintained a positive rating](https://openreview.net/forum?id=llZvP967uJ&noteId=j11H9mdfBl), singled out this evidence and retained a novelty reservation.
* [wqCQ](https://openreview.net/forum?id=llZvP967uJ&noteId=fyl9z1zXXF) questioned the mechanism's novelty, smooth spectra, cross-layer coupling, rollouts and real implementation. [The response](https://openreview.net/forum?id=llZvP967uJ&noteId=LODGL14ku1) reports multiplying energy by observed downstream gain. On small turbulence the two-bit error ratio falls from 3.44 to 2.04. [Table 6, p. 14](https://openreview.net/pdf?id=llZvP967uJ#page=14) still favors truncation plus INT8 at 1.17 with fewer effective bits. The same page's Table 7 reports 0.71 in layer 2 of that model, contradicting [Appendix D's](https://openreview.net/pdf?id=llZvP967uJ#page=13) lower bound of 0.97 across individual layers. The reported eight-step width-32 distance from the FP32 rollout reaches 25% versus 98% for uniform. FP32's own 25% error against truth has a different reference. The energy result coexists with higher divergence. [The reviewer acknowledged the effort](https://openreview.net/forum?id=llZvP967uJ&noteId=s1N9deM6bI) without stating a changed judgment.
* [5rpL](https://openreview.net/forum?id=llZvP967uJ&noteId=2pzU5RHFRZ) valued lightweight calibration, asked about mixed-precision predecessors, configuration, activations and practical savings. [The response](https://openreview.net/forum?id=llZvP967uJ&noteId=3qFLIi5Dnc) reports layer-wise HAWQ error 5.4 times theirs at three bits, yet band-wise Hessian traces yield 0.93–1.00 times their error on three of four groups. This favors finer allocation units and leaves little basis for claiming a superior sensitivity score. At width 32 a 226.5 MB file becomes 14.2 MB at two bits. Loading expands weights back to FP32. Device memory and inference time are unchanged.

## What the chair still needed

The [revision overview](https://openreview.net/forum?id=llZvP967uJ&noteId=LCa9EU56Tc) and [abstract update](https://openreview.net/forum?id=llZvP967uJ&noteId=HlLOxhS9aG) describe later appendices absent from the archived manuscript. The [chair](https://openreview.net/forum?id=llZvP967uJ&noteId=xGvPR6ZP7G) questioned relevance of the architecture and whether storage constrains any target deployment. That skepticism is a demand for a concrete workload, rather than evidence that file size never matters. For PTQ, freeze the solver, cross the allocation unit with the score, and choose a case where simple priors rank groups differently. Measure whether the resulting file crosses a real storage or transfer budget.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [wqCQ](https://openreview.net/forum?id=llZvP967uJ&noteId=fyl9z1zXXF) | 60 | substantive | Identifies propagation and cross-layer coupling as possible failures. Follow-up gives little diagnostic detail. |
| [5rpL](https://openreview.net/forum?id=llZvP967uJ&noteId=2pzU5RHFRZ) | 60 | substantive | Relates the allocation comparison to existing mixed-precision methods and practical savings. |
| [QdhW](https://openreview.net/forum?id=llZvP967uJ&noteId=M11qv5Xsqv) | 70 | substantive | Matches the samples for fitting the competing spectrum and revisits how strongly to feature the results. |

<!-- checked pages=1-17 reviews=all discussion=all -->
