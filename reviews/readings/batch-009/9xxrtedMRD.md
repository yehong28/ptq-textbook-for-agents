# PolyLoRA — Discrete-Continuous Transversal Updates for Quantized Diffusion Adaptation

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. The chair describes a rebuttal absent from the local archive, so its details are secondhand. Pages 21–29 supply qualitative captions only in the text extraction

[Manuscript](https://openreview.net/pdf?id=9xxrtedMRD#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9xxrtedMRD) · [Chair](https://openreview.net/forum?id=9xxrtedMRD&noteId=XCPvBSF1jK) · [Reject](https://openreview.net/forum?id=9xxrtedMRD&noteId=XCOZS6nkOr)

## What must happen for a trained change to survive?

PolyLoRA personalizes a quantized diffusion model without adding work to IntLoRA’s integer merge at inference. The most useful statement is Proposition 1 (pp. 5, 13). Hold the quantizer and base integer anchor fixed. Each deployed weight changes by the adapter step size times the change in rounded code times its anchor. A zero anchor erases even a real code flip. A nonzero result may still do little to improve denoising.

The authors therefore encourage large movement of the pre-merge code relative to an exponential moving average (FAC), weight changes by the magnitude of their anchors (MAC), and reward varied projected responses across layers (STS). Each layer supplies its own leading activation directions. A penalty and an adaptive barrier modify the denoising loss during training (pp. 5–7, Algorithm 1 on p. 14). The exact deployment identity does not imply that these three continuous scores measure the three events.

## Two tests of whether a diagnostic measures its target

[dNn7](https://openreview.net/forum?id=9xxrtedMRD&noteId=Abc4r9LfBb) supplies a decisive example. With unit steps, moving from −0.4 to 0.4 exceeds the half-step threshold and leaves the rounded state unchanged. Moving from 0.49 to 0.51 changes the code yet fails the threshold. The 2.82-fold gain in Table 5 (p. 15) measures threshold exceedance. Even anchor weighting leaves that mismatch intact. The reviewer also reports a detached barrier score in code and asks what trains the constraint when the explicit penalty vanishes (Table 6, p. 16). If detached, a multiplier can rescale the base gradient while providing no direct gradient toward a higher score. The experiment’s actual code path is unresolved.

[SYmj](https://openreview.net/forum?id=9xxrtedMRD&noteId=bCJRoa6ytn) asks for false positives and misses, the definition of relative deployed gain in Table 10 (p. 17), and the meaning of comparing different layers’ first and second principal directions. Scaling two layers’ responses comparably cannot establish that the same component index represents the same feature. An informative control would permute the two columns independently by layer, preserving each response norm, and test whether the claimed diversity still predicts a measured change in denoising error.

## Which evidence remains useful?

[LaYw](https://openreview.net/forum?id=9xxrtedMRD&noteId=BweafofJ8r) asks for broader tasks, newer backbones and practical speed. The archived version includes a five-subject SDXL pilot and a FLUX comparison with eight subjects and three training seeds. PolyLoRA wins DINO on 23 of 24 paired FLUX observations (pp. 19–20). Table 3 (p. 9) gives training step times of 0.631 versus 0.628 seconds for IntLoRA. Deployment speed remains open. All three reviewers flag the W4A8 DINO shift from 0.4758 in Table 1 to 0.6032 in Table 4. Both mention fifteen subjects. The tables do not explain how to transport the ablation effect to the headline comparison.

According to the [chair](https://openreview.net/forum?id=9xxrtedMRD&noteId=XCPvBSF1jK), the authors reported the actual code-change rate with FAC alone and explained response scaling. Neither answer resolved the paired comparison or direction alignment, and the decision was rejection. Test the measurement first, then the intervention. Record consecutive rounded states with FAC on and off, map them through the actual anchors and measure the sign of the resulting change in held-out denoising loss.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [dNn7](https://openreview.net/forum?id=9xxrtedMRD&noteId=Abc4r9LfBb) | 70 | substantive | Gives counterexamples to the half-step rule in both directions using actual rounding boundaries. |
| [LaYw](https://openreview.net/forum?id=9xxrtedMRD&noteId=BweafofJ8r) | 50 | mixed | Practical timing is pertinent. The extraction already contains limited newer-backbone evidence and no further interpretation is visible. |
| [SYmj](https://openreview.net/forum?id=9xxrtedMRD&noteId=bCJRoa6ytn) | 70 | substantive | Requests both kinds of classification error and checks the denominator of the reported deployed gain. This changes the meaning of a hit. |

<!-- checked pages=1-29 reviews=all discussion=all -->
