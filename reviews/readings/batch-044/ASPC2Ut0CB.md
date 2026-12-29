# Spatiotemporal Forecasting as Planning — A Model-Based Reinforcement Learning Approach with Generative World Models

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix C.3. Figures assessed via their extracted text | Reviews: 4/4 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · ASPC2Ut0CB](https://openreview.net/pdf?id=ASPC2Ut0CB) · [Reject](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=QCGQWfugCt)

## Could the deployed forecaster select the winner?

SFP targets scientific outcomes that pointwise prediction losses may miss. A conditional VQ autoencoder learns to reconstruct the true future with history as context. The policy supplies latent actions to the frozen decoder. Beam search proposes futures and a domain reward selects a target for regression. [Equations 1–5, pp. 4–6](https://openreview.net/pdf?id=ASPC2Ut0CB#page=4). Selection and distillation could work even if the reinforcement learning interpretation fails. Equation 1 asks for expected reward, while fitting the best realized sample in a beam rewards upper tails. For example, an action that rarely scores 1 and usually scores 0 can generate the beam winner over a reliable 0.9 action.

The sharper concern is information availability. [Appendix B, pp. 13–14](https://openreview.net/pdf?id=ASPC2Ut0CB#page=13) defines CSI using observed event labels, energy error using a reference spectrum and SSIM using a reference image. Using these during training is straightforward. [Table 2, p. 9](https://openreview.net/pdf?id=ASPC2Ut0CB#page=9) reports substantial **inference** search overhead, including 880 to 7,500 ms on NSE Earthformer. What ranks candidates before the realized future is available? No deployable proxy is specified. The thread leaves an evaluation ambiguity, without establishing that leakage actually occurred.

## Which objections changed anything?

* [d6hr](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=IJDhfVKL8s) challenges undefined quantities, the disconnect between reconstructed dynamics and reward optimization, and the link to scarce events. The [direct response](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=aMzdcbaUrq) addresses only VQ loss terminology. [d6hr withdraws that objection](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=099GOXN3st). The archived manuscript explains those terms under Equation 3 and cites the VQ work on p. 2. Freezing the world model after reconstruction is compatible with training a separate policy. The policy objective remains the unresolved part.
* [T6Qh](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=AbEsVw7iyc) asks for both state and action in the conditional, rollout horizon, projection, preference pairs and justification of the optimizer. The [reply](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=fxCsLtoX6M) supplies both conditioning arguments and invokes expert imitation but says only that the horizon is short. The [projection explanation](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=2DTEHIhNw7) alternates between matching a latent code and a decoded field. Equation 5 fits a projected field to a selected future, so the reviewer's reading of scalar reward regression also misses the target. [Appendix C.3, p. 16](https://openreview.net/pdf?id=ASPC2Ut0CB#page=16) adds a DPO formula without specifying a normalized likelihood for the continuous predictor.
* [q6AA](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=LkA94yzOdd) names BeamVQ and proposes a failure mechanism. Adding high-frequency noise can match the energy spectrum while damaging motion. The [response](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=FlcIisIa2y) distinguishes iterative updates from inference search and reports rewarded versus random selection. Its cross-metric table gives +11.5% SSIM under TKE-only optimization, exactly the number [Table 1, p. 7](https://openreview.net/pdf?id=ASPC2Ut0CB#page=7) attributes to a **different** benchmark, Prometheus, where SSIM itself is rewarded. A separate NSE run needs identification. A lower CRPS alone cannot exclude missing modes.
* [d4cr](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=Xjml7Sv2dC) asks which reward, how many candidates, what the ablation removes and how preference pairs are constructed. The [answer](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=ePUNJQU42l) maps one reward per dataset, cites PreDiff, gives width ten and explicitly describes inference-only high-reward selection with a frozen policy. A [second answer](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=a4tMTmOKGj) defines the supervised baseline and preference pairs. The [reviewer offers a conditional increase](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=CaU073gQjT) and the [announced additions](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=baxoGh4YYh) are visible. The [chair](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=F0BVN08Iix) estimates 6 to 8 while retaining unresolved novelty, method and rare-event concerns. The reviewer gives no final numeric update.

## A cheap audit

Run the test path with references physically withheld. Record policy-only, same-budget search using observable signals and an explicitly labeled oracle ceiling. For energy matching, phase-scramble the predicted field while preserving Fourier magnitudes and check whether the score notices. For PTQ, hide test answers and remove any unavailable full-precision teacher before choosing the deployed candidate. [Appendix A, p. 13](https://openreview.net/pdf?id=ASPC2Ut0CB#page=13) says LLMs were uninvolved in ideation and writing.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer d6hr](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=IJDhfVKL8s) | 60 | mixed | Identifies the missing bridge from prediction to return and retracts one technical objection. Conflates world-model training with policy training. |
| [Reviewer T6Qh](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=AbEsVw7iyc) | 70 | substantive | Tracks inconsistent conditionals through decoder and planning and asks for concrete probability and horizon definitions. Misreads the regression target. |
| [Reviewer q6AA](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=LkA94yzOdd) | 70 | substantive | Supplies a specific spectral failure mode and a close comparator. Does not verify the rebuttal tables. |
| [Reviewer d4cr](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=Xjml7Sv2dC) | 60 | substantive | Extracts the operational meaning of the no-update ablation. Accepts the answer without asking how reward is observable at test time. |

Additional thread records · [Authors 14](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=1pG7Ke4puD) · [Authors 15](https://openreview.net/forum?id=ASPC2Ut0CB&noteId=xQgKIUCuKJ)

<!-- checked pages=1-16 reviews=all discussion=all -->
