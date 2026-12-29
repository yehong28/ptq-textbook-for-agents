# Predictive Memory Complexity: Persistent-State Requirements for Continual Prediction
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=NZAbSVNeqK) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=NZAbSVNeqK&noteId=3kEP02DKaP)

## What must be stored to predict?

[Sections 3–4](https://openreview.net/pdf?id=NZAbSVNeqK#page=4) charge all persistent, data-dependent state against B bits. Fixed readouts, codebooks and a predetermined schedule are free. The objective is next-step prediction risk, with the option to measure excess over an unlimited-history Bayes predictor. A receiver allowed to keep every prior message faces a different constraint.

For fully observed Gaussian AR(1), [Theorem 1](https://openreview.net/pdf?id=NZAbSVNeqK#page=5) reduces optimal risk to innovation variance plus the squared AR coefficient times optimal scalar distortion at 2^B points. Once the state is known, any randomized or history-dependent selection mixes errors from that finite set. The nearest value wins pointwise. [Appendix B](https://openreview.net/pdf?id=NZAbSVNeqK#page=14) tracks growth of the marginal variance at fixed absolute error, giving bounded, logarithmic and linear leading orders for stable, critical and explosive dynamics. The explicit uniform construction carries extra logarithms. Claiming the tighter additive constants in §4.2 needs the sharper quantization rate invoked in §4.1.

The hidden binary process is more informative. [Appendix C](https://openreview.net/pdf?id=NZAbSVNeqK#page=16) gives a four-label belief quantizer with absorbing states and long-run Brier risk 0.25. Storing the last two observations instead gets about 0.2402. The exact one-bit argument concerns time-homogeneous updates and fixed readouts. [Pages 19–20](https://openreview.net/pdf?id=NZAbSVNeqK#page=19) distinguish the oracle cost of representing an already known belief from two feasible ways to construct a prediction. Window retention exploits forgetting. A recursively quantized grid trades finer resolution against accumulated rounding. The better upper bound alone cannot locate an optimal switching point.

## Four responses to the cache claim

There is no archived author response. The [chair](https://openreview.net/forum?id=NZAbSVNeqK&noteId=15HPwVqVW0) confirms nonparticipation and recommends rejection over the disputed threshold, modest extensions and lack of an empirical bridge.

* [QoiP](https://openreview.net/forum?id=NZAbSVNeqK&noteId=uds4AKdUIm) supplies a direct falsification of the exact normalized gap in [Eqs. 20–21](https://openreview.net/pdf?id=NZAbSVNeqK#page=8). For one dimension, one position and one bit with nonzero correlation, optimal Gaussian binary quantization leaves 1 − 2/π ≈ 0.3634 of the available gap, versus the asserted 0.25. The abstract also gives a correlation-dependent threshold where Theorem 5 asserts a constant half bit. [Appendix E](https://openreview.net/pdf?id=NZAbSVNeqK#page=22) assumes independent coordinates justify separate scalar encoders. This needs an explicit encoder restriction or a joint converse, and even a valid lower bound needs matching achievability.
* [q6NY](https://openreview.net/forum?id=NZAbSVNeqK&noteId=1KjDO6QYW4) rates the HMM comparison as the most promising contribution. Variance growth and changing the state law reuse the observable reduction. A partly observed cache or a restricted attention model with an explicit filtering state would test what memory is actually buying.
* [HcTx](https://openreview.net/forum?id=NZAbSVNeqK&noteId=zIaBgX0LFe) asks for a concrete learning problem with unknown or learned states, readable claims and a precision sweep on token losses. The 144 GPT-2 head measurements provide lag-one correlations alone. The paper itself calls this a scale check.
* [wjLd](https://openreview.net/forum?id=NZAbSVNeqK&noteId=ec4drbsXCi) independently tracks the inequality direction. At half a bit the bound, where applicable, permits at most half the improvement. The reviewer asks which dynamical regime describes a cache and how prediction error changes with capacity.

## Further correction and practical experiment

[Appendix D](https://openreview.net/pdf?id=NZAbSVNeqK#page=20) states innovation independence only from the current observation. For recursive predictors the orthogonality step needs zero conditional mean given the available past. For example, alternate two independent fair signs forever. Consecutive signs are independent, so with coefficient zero the stated one-step independence holds. Two bits retaining the last pair predict perfectly, violating the claimed unit innovation floor. [Page 21](https://openreview.net/pdf?id=NZAbSVNeqK#page=21) also temporarily equates a general source's entropy with Gaussian entropy before introducing the needed KL correction. [Page 10](https://openreview.net/pdf?id=NZAbSVNeqK#page=10) discloses AI assistance with language and structure.

For PTQ compare keeping a short high-precision window with a longer low-precision one at matched persistent bytes, including scales and recurrent state. Evaluate key prediction, attention output and token loss separately. The difference between oracle and recursive belief coding suggests measuring the cost of repeatedly updating compressed state alongside a once-quantized reference.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [QoiP](https://openreview.net/forum?id=NZAbSVNeqK&noteId=uds4AKdUIm) | 70 | substantive | Provides an exact one-bit numerical contradiction and asks which encoder class the proof covers. The scalar case settles the equality claim but leaves a joint bound open. |
| [q6NY](https://openreview.net/forum?id=NZAbSVNeqK&noteId=1KjDO6QYW4) | 60 | substantive | Prioritizes partial observability over variance substitutions and identifies possible structured attention and filtering models. Does not address the disputed proof transition. |
| [HcTx](https://openreview.net/forum?id=NZAbSVNeqK&noteId=zIaBgX0LFe) | 50 | mixed | Identifies the missing link from key autocorrelation to token loss and proposes measuring it. Gives little specific evidence on the hidden-state result or proof. |
| [wjLd](https://openreview.net/forum?id=NZAbSVNeqK&noteId=ec4drbsXCi) | 60 | substantive | Tracks the inequality through normalization and distinguishes a ceiling on recovered gain from equality. The suggested empirical test still needs an explicit cache model. |

<!-- checked pages=1-23 reviews=all discussion=all -->
