# Compression Aware Certified Training
Coverage | Paper: archived extracted text pp. 1–24 of 24 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 9 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=qosa4cpy2i) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=qosa4cpy2i&noteId=0dTwOYy1kn)

## Where does the certificate come from?

The intended deployment is a single trained checkpoint from which several compressed variants can be produced. [Equations 5–8](https://openreview.net/pdf?id=qosa4cpy2i#page=5) move from searching for the best variant at each rate to averaging a mixture of ordinary and robust losses on a small refreshed set. For pruning, the authors use the full model plus a sampled masked model. For quantization, [Eq. 9](https://openreview.net/pdf?id=qosa4cpy2i#page=6) substitutes adversarial weight perturbations (AWP) for discrete rounding. [Section 2.2](https://openreview.net/pdf?id=qosa4cpy2i#page=3) explains that SABR training uses a smaller box around a difficult example. The actual reported certificate comes separately from verifying the resulting classifier over an input neighborhood. [Section 5](https://openreview.net/pdf?id=qosa4cpy2i#page=7) specifies αβ-CROWN with 300 seconds per input. [Appendix F.6](https://openreview.net/pdf?id=qosa4cpy2i#page=22) switches to α-CROWN for larger cases.

[Table 2](https://openreview.net/pdf?id=qosa4cpy2i#page=8) makes the motivation concrete. At CIFAR-10 radius 8/255 the reported certified accuracy of SABR goes from 35.13% to 1.12% with INT8. CACTUS goes from 32.65% to 28.81%. QA-IBP records 20.75% at INT8. [Table 16](https://openreview.net/pdf?id=qosa4cpy2i#page=23) reports another SABR→PTQ result of 4.6% and sequential QAT at 9.3%. Clarify the two PTQ setups before treating either gap as intrinsic to rounding. At 70% local unstructured pruning, the gain over SABR is only 0.73 points against [three-run standard deviations](https://openreview.net/pdf?id=qosa4cpy2i#page=20) over one point each. The strength of evidence varies by intervention.

## Read the second round of the theorem dispute

[AbHd](https://openreview.net/forum?id=qosa4cpy2i&noteId=7VXMDS5Q9F) questioned whether Theorem 4.1 adds more than feasibility, noted inconsistencies in symbols and radius, and asked how masks, verification and training costs were handled. The [first answer](https://openreview.net/forum?id=qosa4cpy2i&noteId=0Z5eCvBp9J) describes refreshed samples and a certified-and-correct count divided by all test examples. The [schedule ablation](https://openreview.net/forum?id=qosa4cpy2i&noteId=eD7hi8g7nY) gives 30.4% certified with warmup versus 26.1% direct linear. Yet [Eq. 7](https://openreview.net/pdf?id=qosa4cpy2i#page=5) and [Algorithm 1](https://openreview.net/pdf?id=qosa4cpy2i#page=17) multiply *standard* loss by λ, so λ = 0 leaves only robust loss. The prose calls that a standard-only warmup. The actual implementation must resolve this direction before the experiment can be reproduced.

After [AbHd pressed again](https://openreview.net/forum?id=qosa4cpy2i&noteId=Qo923gxtAl), the [authors' defense](https://openreview.net/forum?id=qosa4cpy2i&noteId=Uk4zk6dv32) went beyond the proof, claiming a guaranteed descent direction for the quantized loss. [Appendix D](https://openreview.net/pdf?id=qosa4cpy2i#page=19) proves the following narrower fact. For nearest uniform rounding with no saturation, every coordinate moves by at most half a step. If η is at least that large, the *exact maximum* of the specified combined loss over the weight box exceeds or equals its value at the rounded weights. Three limitations follow.

1. A pointwise upper bound need not share a descent direction with the bounded function. Inside a rounding cell the rounded objective can be locally constant while the upper envelope slopes.
2. A perturbation found by finite gradient ascent is a feasible value below or equal to the maximum. It need not dominate the rounded point. The theorem also concerns a sum of losses, with different weighting in the actual outer objective.
3. Verify the actual maximum discrepancy for clipping and floating-point formats. FP16 has varying step size. Per-checkpoint input verification does not simultaneously certify every possible compression choice.

The reviewer had a weaker case against sampling itself. The [cost response](https://openreview.net/forum?id=qosa4cpy2i&noteId=3urFK32cFA) compares 416 minutes and 32.46% certified at 70% pruning with 1,124 minutes and 32.51% for dense sampling. Two networks per batch do not imply two static variants throughout training. The measured 12.8 to 23.7 GB memory change is meaningful. The quantization runtime still needs reconciliation between [Appendix E](https://openreview.net/pdf?id=qosa4cpy2i#page=19), 365 minutes, and Table 16, 416.

## What the other reviews add

[7Fvw](https://openreview.net/forum?id=qosa4cpy2i&noteId=BYFI7aT5j5) also caught the factor of two, highlighted SABR's uncompressed advantage and requested visible costs and extreme sparsity results. The [authors](https://openreview.net/forum?id=qosa4cpy2i&noteId=HDXfb09mpX) corrected the condition to q ≤ 2η and narrowed the operating point. The reviewer [kept a provisional 8](https://openreview.net/forum?id=qosa4cpy2i&noteId=bkTjwfMrcP), pending the AbHd exchange.

[Fxhk](https://openreview.net/forum?id=qosa4cpy2i&noteId=Stikya10CR) identified ATMC as prior joint optimization and asked for a certified analogue, larger domains and an explanation of joint compression losses. The [reply](https://openreview.net/forum?id=qosa4cpy2i&noteId=jhxpqt4JEk) distinguishes a family of deployments from one fixed configuration. The [new ATMC-style comparison](https://openreview.net/forum?id=qosa4cpy2i&noteId=OJ3mPqH0ws) reports 18.64% certified versus 28.35% for CACTUS at 70% sparsity and 16 bits. Clustering and FP16 differ, leaving the source of the gain uncertain. Text and speech remain conjectural.

The [revision notice](https://openreview.net/forum?id=qosa4cpy2i&noteId=Qa9NJ37xvV) and [final summary](https://openreview.net/forum?id=qosa4cpy2i&noteId=erVUy8V47k) document substantial edits. The [chair](https://openreview.net/forum?id=qosa4cpy2i&noteId=2nSJ76LmsH) credits improved positioning and retains scale, cost and rigor concerns. The transferable lesson is to report the training surrogate, actual rounding displacement and verification of each exported model separately. [Page 11](https://openreview.net/pdf?id=qosa4cpy2i#page=11) discloses author LLM writing and editing assistance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [AbHd](https://openreview.net/forum?id=qosa4cpy2i&noteId=7VXMDS5Q9F) | 80 | substantive | Rechecks a revision and challenges the same theorem and measured memory in detail. Treats small training samples too readily as a threat to separate verification. |
| [7Fvw](https://openreview.net/forum?id=qosa4cpy2i&noteId=BYFI7aT5j5) | 60 | substantive | Independently catches the inconsistent radius and separates the operating points. Leaves the exact-versus-approximate maximization gap unexamined. |
| [Fxhk](https://openreview.net/forum?id=qosa4cpy2i&noteId=Stikya10CR) | 70 | substantive | A specific prior optimizer motivates a new constrained baseline and sharper novelty claim. Matching the numeric formats remains open. |

<!-- checked pages=1-24 reviews=all discussion=all -->
