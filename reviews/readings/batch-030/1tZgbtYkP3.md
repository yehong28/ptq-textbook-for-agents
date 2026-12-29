# Visual-to-M/EEG Brain Encoding with Time-Frequency Dual-Path Finite Scalar Quantization

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix A.6. Code observations below are attributed to the reviewer | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 1tZgbtYkP3](https://openreview.net/pdf?id=1tZgbtYkP3) · [Reject](https://openreview.net/forum?id=1tZgbtYkP3&noteId=kFBwrDDN0L)

## Where quantization enters the experiment

The target is the EEG or MEG waveform elicited by an image. [Sections 3.2–3.4](https://openreview.net/pdf?id=1tZgbtYkP3#page=4) combine convolutional tokens with Fourier power features, discard the frequency tokens after attention, reconstruct the signal from quantized tokens and align their mean to frozen image features. The last stage trains a regressor and decoder with token and signal MSE. [Appendix A.2, p. 14](https://openreview.net/pdf?id=1tZgbtYkP3#page=14) specifies 8 × 5 × 5 × 5 choices across four scalar dimensions per token, or 1,000 possible codes. [Section 3.5, p. 6](https://openreview.net/pdf?id=1tZgbtYkP3#page=6) sends predicted proxies directly to the decoder. This establishes discrete training targets. It leaves open whether the actual inference path enforces discrete predictions. The analogy to PTQ is about evidence for a quantizer's role, since the paper trains the representation from scratch.

[Table 1, p. 7](https://openreview.net/pdf?id=1tZgbtYkP3#page=7) reports within-subject correlations of 0.666 and 0.558 against 0.425 and 0.379 for Xu et al. [Table 2](https://openreview.net/pdf?id=1tZgbtYkP3#page=8) removes alignment or either loss. Signal-only gives 0.628 and 0.526, token-only 0.381 and 0.360. Every variant retains both mechanisms in the title.

## What the reviewers actually checked

- [f7U1](https://openreview.net/forum?id=1tZgbtYkP3&noteId=aepNH2PjyK) tests an accounting identity. If predictions, weights and scale match, mean squared error over disjoint channel groups must equal their channel-count-weighted average. Recomputing [Table 5, pp. 15–16](https://openreview.net/pdf?id=1tZgbtYkP3#page=15) gives 0.05117 on EEG and 0.55348 on MEG, compared with reported totals of 0.021 and 0.433. Both totals fall below every subgroup. [Table 4](https://openreview.net/pdf?id=1tZgbtYkP3#page=9) also implies a 0.4246 temporal average on MEG. The reviewer reports that the training script saves the regressor alone after tuning the decoder too. They request replay with both states, split IDs, repetition counts, batch weighting, distributed reductions, the actual flags and clarification of a second projection in alignment. Those are reviewer observations about code, unverified here. Neither leakage nor fabrication follows. The review also distinguishes noise prediction from absent supervision, requests a same-feature direct regressor and shuffled image and mean-response controls, and asks for uncertainty across subjects and runs.
- [aoao](https://openreview.net/forum?id=1tZgbtYkP3&noteId=vDe9kISzbY) questions baseline provenance, scale and conflicting rankings of error versus correlation, wants continuous latents and matched transfer baselines, and identifies a stronger ambiguity. An image-only deterministic predictor cannot provide two different people's responses to the same conditioning input. A pooled mean could shrink the leave-one-subject-out gap in [Appendix A.1's protocol](https://openreview.net/pdf?id=1tZgbtYkP3#page=13). Compare a training-population predictor and an explicitly subject-conditioned model before interpreting the smaller gap as personalization. The review's band-sum concern is weaker. Filtered bands need not constitute an orthogonal decomposition, and correlation can improve despite a scale error.
- [qima](https://openreview.net/forum?id=1tZgbtYkP3&noteId=hzmdo6gqat) accepts the signal-loss evidence, regional pattern and engineering gains, asks for a no-prefix model and equal-budget diffusion comparison and limits the prosthesis claim. The stated identity of baseline protocols is less certain than this review assumes. [Table 6](https://openreview.net/pdf?id=1tZgbtYkP3#page=16) shows only a small spread across visual backbones, which leaves the two central ablations outstanding.

The [chair](https://openreview.net/forum?id=1tZgbtYkP3&noteId=nZH4zBgZyY) names the impossible range under common weighting as the principal concern alongside the two missing controls. No author response is archived. [Page 10](https://openreview.net/pdf?id=1tZgbtYkP3#page=10) discloses AI help with manuscript editing, organization, plotting and LaTeX.

## Transfer to PTQ

Save the exact prediction tensor and identifiers for each output. Reconstruct aggregate distortion from disjoint layer or token groups using element counts, then reload every jointly adapted component and repeat. Resolve discrepancies before interpreting a speed–quality frontier. Next cross the frequency path on/off with a matched continuous versus rounded bottleneck. If only the supervised training recipe survives those comparisons, credit it separately from discreteness.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer f7U1](https://openreview.net/forum?id=1tZgbtYkP3&noteId=aepNH2PjyK) | 80 | substantive | Independently reconstructs multiple totals and traces the decoder and checkpoint path through named scripts. Carefully qualifies unverified split and distributed-execution risks. |
| [Reviewer aoao](https://openreview.net/forum?id=1tZgbtYkP3&noteId=vDe9kISzbY) | 70 | substantive | Connects an image-only input to the pooled-subject ambiguity and offers a testable population predictor. The suggested spectral accounting lacks an orthogonality guarantee. |
| [Reviewer qima](https://openreview.net/forum?id=1tZgbtYkP3&noteId=hzmdo6gqat) | 60 | mixed | Uses the token-only loss result to separate one supported choice from the absent frequency ablation. Accepts a matched protocol without establishing its provenance. |

<!-- checked pages=1-16 reviews=all discussion=all -->
