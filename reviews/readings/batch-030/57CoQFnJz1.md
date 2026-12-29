# When the Second GPU Helps — Topology-Aware Mode Selection for Narrow-Interconnect LLM Serving

Coverage | Paper: pp. 1–79, all extracted text including references, through Appendix 34. Some extracted table columns are displaced | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 57CoQFnJz1](https://openreview.net/pdf?id=57CoQFnJz1) · [Reject](https://openreview.net/forum?id=57CoQFnJz1&noteId=njoOJKWu9q)

## What changes the decision

The [abstract and selector, pp. 1–4](https://openreview.net/pdf?id=57CoQFnJz1#page=1) ask which requests merit a second consumer GPU. First screen single, replicated and layer-split configurations for memory. Fit latency against prompt length for each feasible mode. The split's lower fixed cost ΔA should compensate for a higher slope τ until roughly ΔA/τ tokens. A quadratic correction moves that estimate from 769 to 740. Inside twice the fitted RMS error (2,766 ms), empirical mode preferences take over. Updating the slope online leaves the initial intercept crucial. [Figure S2](https://openreview.net/pdf?id=57CoQFnJz1#page=76) places the boundary inside this fallback region. [Table S11](https://openreview.net/pdf?id=57CoQFnJz1#page=28) shows the fragility of extrapolating a crossing from long contexts. Dropping lengths can even reverse the fitted intercept ordering.

The [AI statement, p. 10](https://openreview.net/pdf?id=57CoQFnJz1#page=10) covers the framing, literature, hypotheses, mathematical claims and proofs, figures, code, methods, interpretation and writing. The authors say they ran the measurements and verified the work themselves. They say translation is inapplicable. This disclosure concerns the manuscript only.

## Four objections and the experiments already on record

- [3cnK](https://openreview.net/forum?id=57CoQFnJz1&noteId=m3mNhehR6O) separates the utility of automation from a contradiction about what actually travels on the wire. [Appendix 24](https://openreview.net/pdf?id=57CoQFnJz1#page=66) reports 196 of 196 cache updates local. The trace sees activations and masks at a single boundary. Even its total 39.3 MB at 1,024 tokens implies about 3 ms of pure transfer time at the stated bandwidth. The [walkthrough](https://openreview.net/pdf?id=57CoQFnJz1#page=79) still posits remote KV reads every decode step. A link change can shift the fitted slope [p. 30](https://openreview.net/pdf?id=57CoQFnJz1#page=30) while leaving its decomposition into computation, serialization and bandwidth unresolved. The [matched concurrent pairs, S55](https://openreview.net/pdf?id=57CoQFnJz1#page=70) select exactly always-split. This isolates the price of choosing a different mode, without showing any benefit from fitting the crossover.
- [pAyr](https://openreview.net/forum?id=57CoQFnJz1&noteId=10Or3zlHgY) follows the alleged incremental wins through three incompatible exhibits. [Appendix 5.5](https://openreview.net/pdf?id=57CoQFnJz1#page=29) credits the fit for split wins at 512 and 1,024 and the gate for the entire gain of ten off-grid cells. [S7](https://openreview.net/pdf?id=57CoQFnJz1#page=25) supersedes both short wins. [S53](https://openreview.net/pdf?id=57CoQFnJz1#page=68) again favors replicas there and finds split wins at 1,280 and 1,536 by only 428 and 478 ms. Also, the 7–27% gains over automatic placement in [Figures S3–S4](https://openreview.net/pdf?id=57CoQFnJz1#page=77) use a balanced 14/14 boundary while the high-entropy cluster ends at layer 3. Hold boundary count and balance fixed before crediting entropy.
- [6iZ4](https://openreview.net/forum?id=57CoQFnJz1&noteId=WjyQhD387r) asks which objective the selector optimizes when latency, throughput and admission diverge. The [arrival simulations](https://openreview.net/pdf?id=57CoQFnJz1#page=52) cannot price reconfiguration on a single occupied pair of cards. [Appendix 29](https://openreview.net/pdf?id=57CoQFnJz1#page=72) sets topology at worker bring-up. [S52](https://openreview.net/pdf?id=57CoQFnJz1#page=67) computes an exploration mixture on measured stationary outcomes. Neither substitutes for a changing trace that charges probing, state and transitions to both policies. This reviewer also credits negative evidence. [The FP8 test](https://openreview.net/pdf?id=57CoQFnJz1#page=65) shows why speed alone is inadequate. A faster split slope coincides with retrieval falling from 48/48 to 0/48. A matched two-device cell [p. 66](https://openreview.net/pdf?id=57CoQFnJz1#page=66) reproduces the failure, 8/8 to 0/8.
- [pXYS](https://openreview.net/forum?id=57CoQFnJz1&noteId=kedi3MzEPS) names existing network-aware simulators and raises congestion. Compare the actions these systems actually support. [Section 6.9](https://openreview.net/pdf?id=57CoQFnJz1#page=9) already injects contention and preserves replica wins on 24 cells. That is a limited response to fluctuating production conditions. It grants no evidence for the review's NVLink extrapolation.

[HU8N](https://openreview.net/forum?id=57CoQFnJz1&noteId=EEHBKhtRt6) records four low ratings and no rebuttal. References to revisions within the manuscript are internal evidence.

## What to retain

Long-context feasibility survives as an engineering observation. [S42](https://openreview.net/pdf?id=57CoQFnJz1#page=60) measures the Qwen run. The Llama 65K run required a [gate override](https://openreview.net/pdf?id=57CoQFnJz1#page=9). Count these outcomes separately. Freeze the corrected labels, give both policies identical admission checks, log which requests change action solely because of calibration and replay those disagreements with warm-up order randomized. Report the weighted latency gain on all arrivals after charging calibration. If there are no material decisions left, keep the admission rule and withdraw the claim of measured incremental value from a fitted threshold.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 3cnK](https://openreview.net/forum?id=57CoQFnJz1&noteId=m3mNhehR6O) | 70 | substantive | Connects the remote-cache claim to the placement trace and checks an always-split counterfactual. No independent latency rerun. |
| [Reviewer pAyr](https://openreview.net/forum?id=57CoQFnJz1&noteId=10Or3zlHgY) | 70 | substantive | Follows superseded short wins across S7, S53 and Appendix 5.5 and proposes a fixed-boundary control. Leaves the surviving effect unquantified. |
| [Reviewer 6iZ4](https://openreview.net/forum?id=57CoQFnJz1&noteId=WjyQhD387r) | 60 | substantive | Identifies the missing state and switching costs and asks for one workload objective. Does not reconcile every arrival experiment. |
| [Reviewer pXYS](https://openreview.net/forum?id=57CoQFnJz1&noteId=kedi3MzEPS) | 50 | mixed | Names concrete alternatives and a congestion threat. Leaves overlap untested and overlooks existing contention runs. |

<!-- checked pages=1-79 reviews=all discussion=all -->
