# On the Expressive Power of Weight Quantization in Deep Neural Networks
Coverage | Paper: archived extracted text pp. 1–12 of 12 through references plus all six pages of the separate OpenReview supplement, numbered 13–18, Appendices A–H, extracted text. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=PtCebqZFtC) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=PtCebqZFtC&noteId=KcNzNlmv8E)

## A counterexample obtained by extending the rebuttal

The authors seek a bit threshold for universal approximation and a scaling law for the loss incurred at fixed architecture. The two questions have different quantifiers. [Section 2.2](https://openreview.net/pdf?id=PtCebqZFtC#page=4) counts weights **and biases** as quantized, with ReLU through the output. Its one-bit alphabet is {0, 1}. For n ≥ 2 it gives all integers from −(n−1) to n−1. This is 2n−1 symbols with unit spacing. Enlarging this alphabet increases range without adding a single fractional value.

[Theorem 3](https://openreview.net/pdf?id=PtCebqZFtC#page=5) claims density for n ≥ 2 on continuous functions with narrow networks of unrestricted depth. [Lemmas 1–4 and Theorem 4](https://openreview.net/pdf?id=PtCebqZFtC#page=6) contrast the positive result with failure at one bit. The [separate proof supplement](https://openreview.net/attachment?id=PtCebqZFtC&name=supplementary_material) is essential here. The paper's claim of no LLM assistance on [p. 10](https://openreview.net/pdf?id=PtCebqZFtC#page=10) concerns manuscript writing only.

[bWbs](https://openreview.net/forum?id=PtCebqZFtC&noteId=q5FEoViiFp) observes that unsigned weights forbid cancellation and asks about signed binary. The [authors' answer](https://openreview.net/forum?id=PtCebqZFtC&noteId=XOojmALPzX) is unexpectedly valuable. It observes that integer affine maps and ReLU preserve integer-valued features on integer inputs even for signed binary. The authors mention fractional scales as an escape and identify their experiments as QAT.

**Our check.** Take the compact interval [−1,1] and constant target 1/2. At zero the input is integer. Every layer of Eq. 1 preserves integrality. The identity output activation used in [Appendix F, p. 15](https://openreview.net/attachment?id=PtCebqZFtC&name=supplementary_material#page=3) does too. Every network therefore incurs uniform error at least 1/2. This argument establishes failure for every n in §2.2, refuting the advertised threshold as written. A nonintegral rescaling or a readout with real coefficients would change the model.

## What the separate proofs actually require

[Appendices B–E, pp. 13–15](https://openreview.net/attachment?id=PtCebqZFtC&name=supplementary_material#page=1) choose the sign of an identity-network coefficient according to the input, express a square as a sum indexed by an integer input and use a bit shift in the product construction. Appendix F assembles polynomials from these lemmas. A fixed network needs to implement any branching, bit arithmetic and fractional coefficients internally. No such construction in Eq. 1 is supplied. A finite ReLU network restricted to a line is piecewise affine, ruling out exact squaring on a real interval even with unrestricted real coefficients. For the proposed reciprocal, even the printed limiting product fails at x = 2, where its prefactor vanishes.

[Appendix G, pp. 15–16](https://openreview.net/attachment?id=PtCebqZFtC&name=supplementary_material#page=4) uses a different witness whose values on the chosen input grid are already integers. Integrality alone gives no mismatch there. The claimed zero network output at the origin need not hold with biases. Two units with bias 1 and zero incoming weights, followed by a unit summing both, give 2 at zero even with the unsigned alphabet. This also invalidates the asserted three-value output restriction. The negative theorem still follows from the constant witness above.

## Which rate was actually measured?

[Theorem 5 and Corollary 6](https://openreview.net/pdf?id=PtCebqZFtC#page=7) give a sufficient condition on the maximum parameter perturbation for an output tolerance. Even taking that condition as given, the paper needs a bound on the actual rounding residual versus n. A real coefficient 1/2 stays at distance at least 1/2 from every allowed alphabet. A sufficient tolerance shrinking like n to a negative power does not imply a shrinking achieved residual, a matching lower bound or a minimax rate.

[Appendix H, pp. 16–18](https://openreview.net/attachment?id=PtCebqZFtC&name=supplementary_material#page=5) propagates perturbations through layer norms and then divides the parameter discrepancy by n−1 in its final hypothesis. For n > 1 the absolute tolerance in the main statement can be more restrictive, so the normalization difference alone need not invalidate that implication. The normalized expression is undefined at one bit, and neither formulation shows that a fixed model's rounding error falls as claimed.

- [U3p8](https://openreview.net/forum?id=PtCebqZFtC&noteId=rPWmZDdg4o) asks how the result relates to the three quantization regimes of Ou et al. and requests architecture-dependent rates. The [response](https://openreview.net/forum?id=PtCebqZFtC&noteId=W81lRvq0qC) equates polynomial trends, invokes depth O(2ⁿ) and a separate O(2⁻ⁿ) term. No common error definition, discretization or derivation connects these statements. An upper bound on depth alone cannot establish necessity. The reply's claimed depth experiment is hard to identify in Figures 3–5.
- [a7St](https://openreview.net/forum?id=PtCebqZFtC&noteId=Zn89luY96r) requests raw values, stochastic rounding, sampling details and clearer terminology. The [authors](https://openreview.net/forum?id=PtCebqZFtC&noteId=CTjHpkqg69) confirm uniform sampling, defer a stochastic model and explain the complexity-normalized log metric. A power law becomes linear on log–log axes. Taking only the log of the response and regressing on n, as the reply describes, would instead test an exponential form. [Page 9](https://openreview.net/pdf?id=PtCebqZFtC#page=9) also substitutes accuracy for output discrepancy and parameter count for the architecture factor, leaving the perturbation unmeasured. Neither substitution follows from the theorem.
- The [raw ImageNet table](https://openreview.net/forum?id=PtCebqZFtC&noteId=MOzvYr4mI2) does exist despite the [chair's](https://openreview.net/forum?id=PtCebqZFtC&noteId=75G0pxanpy) assessment that the metric and data request remained outstanding. ResNet-18 jumps from 31.86 at two bits to 69.74 at four and reaches 71.47 at 32. Inception-V3 already reaches 75.14 at two. This is evidence of varying task response. It cannot validate the theorem. The chair treats the rate comparison as partially addressed and the binary scope as unresolved.

## Textbook correction

Separate the alphabet, the scale and the readout before labeling a result by bits. Then distinguish a fixed checkpoint perturbation from retraining and from the best approximation by any network of arbitrary depth. The most informative exchange here is the one that permits an elementary counterexample all three reports missed.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [a7St](https://openreview.net/forum?id=PtCebqZFtC&noteId=Zn89luY96r) | 50 | mixed | The request elicited raw numbers and a sampling clarification. The report credits proof and validation without testing the metric substitutions. |
| [U3p8](https://openreview.net/forum?id=PtCebqZFtC&noteId=rPWmZDdg4o) | 60 | mixed | Identifies a nearby minimax result and asks about architecture rates. Assumes the polynomial conclusion while asking for its interpretation. |
| [bWbs](https://openreview.net/forum?id=PtCebqZFtC&noteId=q5FEoViiFp) | 70 | substantive | Isolates the role of signed cancellation in the binary claim. Accepts the constructive positive result without applying the same alphabet scrutiny. |

<!-- checked pages=1-12 reviews=all discussion=all -->
