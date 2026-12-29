# Shared Residual Geometry Under Adaptation in a Vision-Language-Action Policy

Coverage | Paper: pp. 1–29, all extracted text including references and appendices A–I | Reviews: 3/3 | Discussion: 5/5 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · qD67x7kVIo](https://openreview.net/pdf?id=qD67x7kVIo) · [Reject](https://openreview.net/forum?id=qD67x7kVIo&noteId=xWO5T4e4jP)

## A control that changes the subject

After adapting a damaged policy, do the same motions still account for most of its error? [§3, pp. 4–5](https://openreview.net/pdf?id=qD67x7kVIo#page=4) fixes an OpenVLA-OFT teacher on simulated cube stacking. It quantizes 13 different selections of matrices to ternary weights and adapts the corresponding latent weights for six epochs with imitation and distillation. Each configuration yields an eight-step by six-motion map of mean absolute deviation from the teacher. A mean over all 48 entries measures magnitude. Correlating their ranks across configurations tests agreement about where the discrepancies concentrate.

[Figure 2, pp. 6–7](https://openreview.net/pdf?id=qD67x7kVIo#page=6) illustrates why the distinction matters. B72 recovers 60.7% of scalar error yet raw and adapted ranks have correlation −0.043. Across configurations mean pairwise correlation rises from 0.037 to 0.557, or 0.053 to 0.321 after removing row and column effects. The larger scientific result comes from trying to make the observation disappear.

- Remove teacher distillation. [Table 13, p. 27](https://openreview.net/pdf?id=qD67x7kVIo#page=27) still shows 0.186 to 0.445 on six configurations.
- Remove quantization. Adapt the identical subsets from the full-precision teacher, keeping the head frozen and excluding each quantized counterpart from its reference. [Table 8, p. 23](https://openreview.net/pdf?id=qD67x7kVIo#page=23) reports alignment of 0.421–0.843. The starting discrepancy is zero, so this tests whether the endpoint can arise without quantization. There is no meaningful percentage recovery for those controls.
- Remove the changing reference. [Table 5, p. 19](https://openreview.net/pdf?id=qD67x7kVIo#page=19) still shows higher full-map alignment for every configuration. Yet [Table 7](https://openreview.net/pdf?id=qD67x7kVIo#page=20) shows considerable seed sensitivity after nuisance removal.

## What reviewers still needed

[fdPC](https://openreview.net/forum?id=qD67x7kVIo&noteId=IpPuro0qrO) liked the question but found the three representations difficult to follow and wanted another task or policy and a reason to use the map. The [authors](https://openreview.net/forum?id=qD67x7kVIo&noteId=Bc7uYrlyzr) propose a clearer hierarchy and show higher alignment within **all 19** individual test demonstrations. A post hoc pair, B72 and S2, has nearly identical overall errors of 0.04889 and 0.04895 but opposite relative deficits in translation along x and the first rotation. That establishes localization. [fdPC maintained the score](https://openreview.net/forum?id=qD67x7kVIo&noteId=OdU9MUrddr), including the readability objection after revision.

[WuqS](https://openreview.net/forum?id=qD67x7kVIo&noteId=OXvOXsnFlq) argued the full-precision control should be the headline. The reviewer also challenged high alignment after little recovery, the modest gain over row and column means, and the absence of a warm-start or task benefit. The [reply](https://openreview.net/forum?id=qD67x7kVIo&noteId=xzuSQqSmD1) correctly separates percentage improvement from final error. Three-bit P48 improves by just 7.6% yet ends at 0.0504, below R48's 0.082 after 79% improvement. Their alignment templates differ too. The original [abstract](https://openreview.net/pdf?id=qD67x7kVIo#page=1) already acknowledges the control. The revision promised to center adaptation and demote prediction. No template-based training was tested.

[J3Lx](https://openreview.net/forum?id=qD67x7kVIo&noteId=a4J9MswyXO) praised the bootstrap and controls, yet wanted external tests such as LIBERO, closed-loop performance and a reason to use the full predictor. The [response](https://openreview.net/forum?id=qD67x7kVIo&noteId=M9ZaL1bsSd) makes an important distinction. In [Tables 9–10, pp. 24–25](https://openreview.net/pdf?id=qD67x7kVIo#page=24) the complete mean endpoint beats the additive predictor by 0.019 in rank correlation with interval [−0.001, 0.036]. Its centered-log reconstruction improvement has interval [0.005, 0.011]. This is a small gain in reconstructing shape. Absolute action accuracy is a different outcome. [J3Lx](https://openreview.net/forum?id=qD67x7kVIo&noteId=4k8shOvIyt) judged the concerns partly resolved and kept the score. The [chair](https://openreview.net/forum?id=qD67x7kVIo&noteId=tGTGxJotQc) credited stronger evidence within the task but found external validity, practical consequences and incremental prediction insufficient.

## How to use this in a PTQ study

Name the held-out unit. Here prediction leaves out one configuration while sharing its 19 test demonstrations. [Appendices A and I](https://openreview.net/pdf?id=qD67x7kVIo#page=14) also disclose that four sensitivity-based selections saw all 304 samples before final adaptation and the [bootstrap](https://openreview.net/pdf?id=qD67x7kVIo#page=28) resamples demonstrations conditional on fixed models. To test a useful intervention, build templates entirely on calibration data, exclude the target configuration and compare uniform, additive and full-template weighting at equal training cost. Score new tasks and actual rollouts. More consistent errors can still be consistently harmful.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fdPC](https://openreview.net/forum?id=qD67x7kVIo&noteId=IpPuro0qrO) | 60 | substantive | Questions what decision the representation would change and returns to that concern after the response. |
| [WuqS](https://openreview.net/forum?id=qD67x7kVIo&noteId=OXvOXsnFlq) | 70 | substantive | Checks the map against row and column means and explains why the full-precision control changes the interpretation. |
| [J3Lx](https://openreview.net/forum?id=qD67x7kVIo&noteId=a4J9MswyXO) | 60 | substantive | Asks where the predictor would help in closed loop. Follow-up leaves the unresolved issue unspecified. |

<!-- checked pages=1-29 reviews=all discussion=all -->
