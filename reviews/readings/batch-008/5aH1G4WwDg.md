# Curvature-Corrected Activation Gradients for Binarized Neural Networks

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=5aH1G4WwDg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5aH1G4WwDg) · [Chair](https://openreview.net/forum?id=5aH1G4WwDg&noteId=x17PTlltn2) · [Reject](https://openreview.net/forum?id=5aH1G4WwDg&noteId=MkVDnmENCZ)

## When does a better approximation to one term improve training?

A binary neuron can move only between its two allowed outputs. A continuous loss can slope down toward the interior at the positive endpoint even when going all the way to the negative endpoint would increase loss. Figure 2 (p. 5) makes this concrete with squared loss toward 0.5 and outputs ±1.

Under regularity at threshold crossings, the scalar population gradient depends on the finite loss jump. Proposition 1 and Eqs. 7–13 (pp. 3–4, derivation p. 12) separate error in the derivative surrogate from error in using a local tangent to approximate that jump. Holding the surrogate fixed, exact curvature improves the order bound for the latter term from quadratic to cubic in output scale under bounded derivatives. The two errors can cancel (pp. 8–9). Even the idealized correction therefore has no general guarantee on total bias.

Equation 17 substitutes a shared moving average of squared gradients for diagonal curvature and a clipped residual for the theoretical offset. Figure 6 (pp. 13–14) compares all four combinations of moving versus constant scale and residual versus offset, branching from common checkpoints. This supports the design on C4, while leaving open why it works. Table 1 (p. 6) shows consistent single-seed gains from 30M to 1.6B. At 1.6B with Hadamard transforms, CAGE perplexity improves from 17.67 to 17.50. BF16 is still at 10.53.

## Three different tests of a practical approximation

[hASH](https://openreview.net/forum?id=5aH1G4WwDg&noteId=u7UIzI5iuK) worries that modest gains may cost substantial time and memory. The [fused comparison](https://openreview.net/forum?id=5aH1G4WwDg&noteId=44Vm3dWqth) recomputes residuals during backward. Corrected steps cost 6.79–9.10% more on eight H100s, with nearly unchanged peak allocation. Applying this to the last tenth of training implies an estimated 0.68–0.91% overall overhead. [hASH](https://openreview.net/forum?id=5aH1G4WwDg&noteId=eps6oO4pRj) maintains weak acceptance.

[7x1x](https://openreview.net/forum?id=5aH1G4WwDg&noteId=4ViGxcwmNs) asks for a precise algorithm, originality against weight methods, direct measurement of bias, scope beyond binary language models and clarification of AI use. The [implementation and toy measurement](https://openreview.net/forum?id=5aH1G4WwDg&noteId=E1bpnU7cUQ) specify that the previous statistic corrects the current gradient before the incoming gradient updates the statistic. Mean absolute minibatch gradient error falls from 0.19624 to 0.14639, still far from 0.01528 with exact curvature. This includes sampling noise. The [weight extension](https://openreview.net/forum?id=5aH1G4WwDg&noteId=omG94jthDq) and [authorship clarification](https://openreview.net/forum?id=5aH1G4WwDg&noteId=9rbTdqk9lV) accompany a [score increase](https://openreview.net/forum?id=5aH1G4WwDg&noteId=u0gEiiVsam).

[p6pF](https://openreview.net/forum?id=5aH1G4WwDg&noteId=h157u9b4Tt) asks for replication, a closer comparator, timing and the missing connection between theory and implementation. [Three seeds through 100M](https://openreview.net/forum?id=5aH1G4WwDg&noteId=PLE9Tbcj0S) confirm paired gains. [Fixed-EWGS](https://openreview.net/forum?id=5aH1G4WwDg&noteId=E8Q1BVNiak) roughly matches the new method at small sizes but trails at 430M and 800M when both correct weights and activations. That changes the intervention from Table 1. [Window tests](https://openreview.net/forum?id=5aH1G4WwDg&noteId=iJxdv7wWPq) favor late application with retuning. Starting from scratch gives no appreciable gain. [p6pF](https://openreview.net/forum?id=5aH1G4WwDg&noteId=sxju53XQpE) remains unconvinced. A [later two-layer example](https://openreview.net/forum?id=5aH1G4WwDg&noteId=H6F90vYgGd) reports closing 82.6% of the gradient-error gap across five seeds, without a further archived reviewer verdict.

## What the split teaches

The [chair](https://openreview.net/forum?id=5aH1G4WwDg&noteId=x17PTlltn2) leans negative despite two favorable reviewers and the [decision](https://openreview.net/forum?id=5aH1G4WwDg&noteId=MkVDnmENCZ) is rejection. For a follow-up, sample coordinate flips in an actual small language model and measure the finite loss jumps. Compare the tangent, exact diagonal approximation and practical rule on identical examples, early and late. This directly tests the proposed explanation for the schedule even when the full population gradient is inaccessible.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hASH](https://openreview.net/forum?id=5aH1G4WwDg&noteId=u7UIzI5iuK) | 70 | substantive | Prices the correction in backward memory and step time and revisits the measured fused comparison. |
| [7x1x](https://openreview.net/forum?id=5aH1G4WwDg&noteId=4ViGxcwmNs) | 60 | substantive | Asks for direct bias measurements and the implemented algorithm. Questions about author disclosure are separate from reviewer process. |
| [p6pF](https://openreview.net/forum?id=5aH1G4WwDg&noteId=h157u9b4Tt) | 70 | substantive | Distinguishes replicated early gains from a convincing comparison with closer competitors after receiving the short runs. |

<!-- checked pages=1-15 reviews=all discussion=all -->
