# Self-Consistent and Extremal Activation Functions — A Variational Theory of Activation Design

Coverage | Paper: pp. 1–9, all extracted text including references, with interleaved two-column text. The expanded revision and supplement described in the replies are outside this copy | Reviews: 3/3 | Discussion: 5/5 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · waIraBjnc0](https://openreview.net/pdf?id=waIraBjnc0) · [Reject](https://openreview.net/forum?id=waIraBjnc0&noteId=pYiUp99kxs)

## Where does the theorem still buy anything?

Freeze network weights and optimize a shared activation near its original shape. [Theorem 6 and Corollary 7](https://openreview.net/pdf?id=waIraBjnc0#page=3) express the critical **correction** as a sum of shifted kernels. The network computes the shifts through its own preactivations, which in turn depend on the correction. This is the interesting fixed point. The [separate extremal problem](https://openreview.net/pdf?id=waIraBjnc0#page=4) pins values on a finite set and minimizes a uniform sensitivity bound by piecewise-linear interpolation. These are different problems. [E5](https://openreview.net/pdf?id=waIraBjnc0#page=9) even includes the entire test set in constructing the interpolant. Its agreement to machine precision is an implementation check on the supplied set.

## A reviewer extracts a negative experiment worth keeping

[M9PD](https://openreview.net/forum?id=waIraBjnc0&noteId=a1gPSfycYT) challenges three steps. [Lemma 4](https://openreview.net/pdf?id=waIraBjnc0#page=2) assumes a Lipschitz gradient on an entire Sobolev ball despite moving evaluation points. The bounded base-function assumption excludes the experimental GELU. And [Appendix C](https://openreview.net/pdf?id=waIraBjnc0#page=8) multiplies a sampled maximum by three, which supplies no certified upper bound. The decisive question is how much improvement remains at a genuinely certified regularization strength.

The [authors concede the first two errors and report E9](https://openreview.net/forum?id=waIraBjnc0&noteId=aJos9wtc9x). The derivative can vary as the square root of displacement under the original control. The proposed revision bounds curvature at one member of a pair and replaces whole-ball strong convexity with quadratic growth around the critical point. It also relaxes boundedness of the activation while imposing a bounded Lipschitz derivative on the base. The reported certified threshold near 250 is roughly a thousand times the sampled threshold. At that strength, test loss moves by at most 10⁻⁷. The claimed all-positive-λ line-search result below that threshold reaches stationarity, with uniqueness and global optimality relinquished. These are rebuttal claims. The archive still has the original Appendix C with experimental protocols.

## Two practical questions reveal different limits

- [8Fxq](https://openreview.net/forum?id=waIraBjnc0&noteId=yHCwdTj0E7) asks about inaccessible reference 17, absent code, frozen weights and the room left when knots are dense. The [answer](https://openreview.net/forum?id=waIraBjnc0&noteId=vZdkCk5zAC) reports a slope ratio within 2 × 10⁻⁷ of one. Pinning values leaves almost no improvement in this bound. The regularized repair can move further because values are free. The [general response](https://openreview.net/forum?id=waIraBjnc0&noteId=Vfcg2b2Iqm) claims replacement proofs and a code supplement, neither checked here.
- [rk7K](https://openreview.net/forum?id=waIraBjnc0&noteId=wtqRCLeEv3) struggles to verify the argument but suggests quantization as a motivating problem. The [E8 reply](https://openreview.net/forum?id=waIraBjnc0&noteId=rXyqNrR8Fd) tests five seeds on each of two MLP datasets using 1,000 calibration and 2,000 selection samples. On MNIST at three bits, mean loss moves from 0.135 to 0.098 with per-neuron design, 0.091 with bias correction requiring the undamaged network, and 0.088 for the combination. On CIFAR-10 at three bits, scale-and-bias tuning beats shared design 1.53 to 1.55. The clearer win is synthetic saturation, where shared design gives 1.47 versus 1.58 for bias tuning. Parameter storage and runtime for these new functions remain open.

The [chair](https://openreview.net/forum?id=waIraBjnc0&noteId=L6hMxaghWf) credits originality and the improved response but finds certified benefit negligible and the useful experiments narrow. The [authors' later disclosure](https://openreview.net/forum?id=waIraBjnc0&noteId=P0hRrOFqGC) describes extensive Claude assistance with code, drafting, adversarial reading, proof checks and theorem suggestions plus AI-assisted rebuttal editing. This concerns authorship of the submission, separate from the official reviews.

## Transfer to PTQ

Plot actual loss recovery and certificate validity on the same regularization axis. Report the strongest improvement **inside** the guaranteed region even when it rounds to zero. Retain a weaker, accurate theory of the useful range and compare against repairs with the same access to original weights.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 8Fxq](https://openreview.net/forum?id=waIraBjnc0&noteId=yHCwdTj0E7) | 60 | substantive | Connects the unavailable dependency to a concrete dense-interpolation limit. Explicitly disclaims depth in the function-space analysis. |
| [Reviewer M9PD](https://openreview.net/forum?id=waIraBjnc0&noteId=a1gPSfycYT) | 70 | substantive | Identifies the exact moving-derivative obstruction, GELU mismatch and direction of the sampled bound. Does not verify the replacement proof. |
| [Reviewer rk7K](https://openreview.net/forum?id=waIraBjnc0&noteId=wtqRCLeEv3) | 50 | mixed | Identifies an unavailable dependency and suggests quantization repair. Provides little independent mathematical assessment. |

<!-- checked pages=1-9 reviews=all discussion=all -->
