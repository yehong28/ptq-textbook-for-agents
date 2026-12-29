# DiSTAR: Diffusion over a Scalable Token Autoregressive Representation for Speech Generation
Coverage | Paper: archived extracted text pp. 1–16 of 16 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=2EQPpEZtEK) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=2EQPpEZtEK&noteId=tpAcFQka13)

## What becomes optional when the last codebooks are removed?

This is a speech codec and generation paper. Its quantization concerns discrete audio representations. For a PTQ reader the transferable question is which component learns to tolerate a missing refinement stage.

[Sections 3.1–3.3](https://openreview.net/pdf?id=2EQPpEZtEK#page=4) use an autoregressive transformer across patches and a bidirectional masked model within a patch. The former provides a hidden conditioning state built from text and completed windows, the latter predicts residual vector quantizer (RVQ) codes across frame positions and codebook depth. The sketch in the formulation is a hidden vector, with no specified separate coarse-code supervision. Masked sites incur weighted cross-entropy. An EOS symbol allows termination without a duration predictor. [Sections 3.4–3.5](https://openreview.net/pdf?id=2EQPpEZtEK#page=6) introduce codec-derived embedding initialization, randomly drop a suffix of RVQ tiers in training, and reshape confidence by time and tier at generation. The codec produces 64 frames per second, with nine stages of 65,536 entries. Raw fixed-width indices would cost 1,024 bits/s per tier before overhead. Removing three tiers saves a third of that payload. The causal model still steps once per output stride and each patch still needs iterative refinement.

## Three reviews, no author rebuttal

- [rLfL](https://openreview.net/forum?id=2EQPpEZtEK&noteId=ojQvbXl8X8) saw limited novelty over continuous next-patch generation, questioned writing, conflicting performance claims, a changing baseline set and absence of listener and sample counts. [Table 1](https://openreview.net/pdf?id=2EQPpEZtEK#page=8) supports an intelligibility result. Medium achieves 1.32% word error on Seed-TTS versus F5TTS's 1.35%. Yet speaker similarity is .66 versus .71 for E2TTS, and UTMOS is 4.05 versus DiTAR's 4.15. [Table 2](https://openreview.net/pdf?id=2EQPpEZtEK#page=9) adds CosyVoice 2 and FireRedTTS and omits a DiTAR score despite naming it in the caption. The criticism about ablations should be narrowed. [Appendices C–D](https://openreview.net/pdf?id=2EQPpEZtEK#page=14) do compare guidance and patch size, although neither isolates the contribution from changing representation.
- [tPVS](https://openreview.net/forum?id=2EQPpEZtEK&noteId=5KZcUseHun) accepted the practical attraction of alignment-free generation, then asked what the AR component emits, whether training is joint, how much iterative diffusion costs, and how speaker identity holds up over minutes or noisy prompts. The shared loss and [two learning rates](https://openreview.net/pdf?id=2EQPpEZtEK#page=14) suggest joint training. The decisive control proposed is a size- and data-matched purely autoregressive discrete counterpart. Keep the codec and text frontend fixed, then separately measure detail, word error, latency to first audio and real-time factor. Twenty-four function evaluations per patch versus ten for the cited DiTAR setup cannot establish comparable wall time. The reviewer asks for pruning results even though [Figure 2](https://openreview.net/pdf?id=2EQPpEZtEK#page=9) already describes minimum word error around six tiers and increasing speaker similarity with depth. A listener study by depth remains missing.
- [mwhZ](https://openreview.net/forum?id=2EQPpEZtEK&noteId=oBwROuronm) separated the codec decoder's exposure to missing codebooks from the generator's exposure, asked whether copied embeddings help and challenged distribution-shift and speaker claims. The 3.31 ± .25 versus 3.29 ± .19 subjective similarity comparison is too close to claim superiority without a paired analysis. [Appendix A](https://openreview.net/pdf?id=2EQPpEZtEK#page=13) limits evidence to English and a particular codec. The assertion about continuous models' brittleness needs the same perturbations applied to both systems.

The [chair](https://openreview.net/forum?id=2EQPpEZtEK&noteId=rJL1oztksT) cites missing attribution and overstatement, with no response. [Appendix F](https://openreview.net/pdf?id=2EQPpEZtEK#page=16) discloses author LLM language polishing. No reviewer reports using one.

## Test the dependency in both directions

Cross codec dropout on/off with generator dropout on/off, training the generator against its matched codec in each case. At each retained depth first decode ground-truth codes, then generated codes. If resynthesis is stable and generation drifts, a better codec alone cannot solve the deficit. Repeat over clean and noisy prompts while reporting intelligibility and identity separately. The PTQ analogy is to perturb a stored representation, test its fixed decoder, then test a producer trained to anticipate that perturbation. This paper supplies a hypothesis for that experiment.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [rLfL](https://openreview.net/forum?id=2EQPpEZtEK&noteId=ojQvbXl8X8) | 60 | substantive | Catches inconsistent metric claims and comparator sets, and asks about listener sampling. Misses the appendix ablations. |
| [tPVS](https://openreview.net/forum?id=2EQPpEZtEK&noteId=5KZcUseHun) | 70 | substantive | Proposes a matched AR-only control and asks how to distinguish stability from acoustic detail. Some pruning evidence is already available. |
| [mwhZ](https://openreview.net/forum?id=2EQPpEZtEK&noteId=oBwROuronm) | 70 | substantive | Separates codec robustness from generator exposure and checks the speaker claim against both metrics. No direct dropout comparison was run. |

<!-- checked pages=1-16 reviews=all discussion=all -->
