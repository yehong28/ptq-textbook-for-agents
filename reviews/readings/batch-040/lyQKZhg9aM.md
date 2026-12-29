# Coverage-Gated Coalitional Coding for Multi-Modal Discrete Tokens

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=lyQKZhg9aM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=lyQKZhg9aM) · [Chair](https://openreview.net/forum?id=lyQKZhg9aM&noteId=hBkkU0jWkW) · [Reject](https://openreview.net/forum?id=lyQKZhg9aM&noteId=X0IC60f570)

## What should separate encoders agree to send?

Suppose the target is the product of two independent, centered Gaussian measurements. Observing just one leaves the conditional mean at zero. If each sensor has a small average transmission budget, both should describe the **same subset of samples** well. Spending a little on every sample can waste information because reconstruction requires both factors. At half the symmetric setup rate, predicted squared error is 0.744 for coordinated transmission versus 0.782 for uniform spending (Table 2, p. 7). These numbers concern Gaussian test channels, not a measured finite-alphabet codec.

Equation 1 needs the optimization qualifier in Theorem 1 (p. 3). An encoder that ignores its input satisfies any positive information ceiling and still gives full distortion. The product formula gives the minimum attainable under the ceilings. The distinction also matters for a peak budget. Table 1 reports error around 0.595 for signs at one bit per factor versus 0.439 for Gaussian observations of the same mutual information. An actual single binary symbol cannot implement the optimal Gaussian channel here.

## Where the new mathematics lives

[6k2R](https://openreview.net/forum?id=lyQKZhg9aM&noteId=CyH0pbF1dV) singles out Theorem 18 in Appendix F (pp. 25–26). Even with unequal rates, one need only mix silence with a proportional increase in every rate up to a contact surface. A global supporting plane rules out better mixtures in other directions. This is sharper than the familiar equal-rate two-factor threshold. The reviewer doubts its practical reach and asks about independence. The paper explicitly disclaims independence for Flickr8k (p. 8).

[XgKh](https://openreview.net/forum?id=lyQKZhg9aM&noteId=HHYxUY6U0V) asks for that distinction and the operational recommendation up front. The reviewer also separates a deterministic regret bound from a statistical guarantee. If every marginal gain estimate misses by at most ε, selecting L tokens can cost at most 2Lε relative to the optimum (pp. 5, 29). Agreement between validation halves cannot establish this premise. Both halves could share the same bias.

[kizn](https://openreview.net/forum?id=lyQKZhg9aM&noteId=KTqPPLHjzS) identifies a decisive control. Give a classical dynamic program the same three measured reconstruction curves. It already makes the reported allocation without the Gaussian analysis (pp. 14, 16–17). Furthermore, joint tokens contribute to reconstruction but never enter retrieval. At eight tokens the allocator improves summed MSE from 1.32 to 1.10 against specific-only coding, while mean recall at one falls from 0.0592 to 0.0335 (Table 7 and discussion, p. 9). Allowing several targets to reuse messages would also exceed the converse in Definition 11.

## Make a prediction before measuring the curves

Fit the theoretical rule using only low-budget observations. Predict which joint branch warrants the next two slots, then score on a task that can consume both inputs. Compare equally data-limited extrapolation from a simpler model. Keep full-curve optimization as an upper benchmark for the measured objective. This gives mathematical structure a chance to save measurements.

The [chair](https://openreview.net/forum?id=lyQKZhg9aM&noteId=hBkkU0jWkW) cites revised token experiments and additive comparisons but still rejects on downstream evidence and exposition. No author responses appear in either archived notes file and the described replacement cannot be verified from this manuscript. Pages 9–10 disclose author AI assistance with theory development, methodology, proof writing, interpretation and literature analysis.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [6k2R](https://openreview.net/forum?id=lyQKZhg9aM&noteId=CyH0pbF1dV) | 70 | substantive | Identifies the radial two-point mixture and supporting-plane proof as a specific contribution. The paper already disclaims Gaussian independence on real data. |
| [XgKh](https://openreview.net/forum?id=lyQKZhg9aM&noteId=HHYxUY6U0V) | 70 | substantive | Separates validation disagreement from a population error bound and distinguishes the prior two-factor result. Gives less detail on the unequal-rate extension. |
| [kizn](https://openreview.net/forum?id=lyQKZhg9aM&noteId=KTqPPLHjzS) | 70 | substantive | Explains how empirical optimization can bypass the stated theory and why a decoder excluding joint tokens changes the ranking. Message reuse is already explicitly outside the theorem. |

<!-- checked pages=1-30 reviews=all discussion=all -->
