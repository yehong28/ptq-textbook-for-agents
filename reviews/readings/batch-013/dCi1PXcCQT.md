# QAttrib-MoE — Runtime-Controlled Attribution of Cross-Precision Trajectory Divergence in Mixture-of-Experts Inference

Coverage | Paper: pp. 1–8 of 8 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision, no archived reply despite the chair mentioning a rebuttal

[Manuscript](https://openreview.net/pdf?id=dCi1PXcCQT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=dCi1PXcCQT) · [Chair](https://openreview.net/forum?id=dCi1PXcCQT&noteId=BtSA5F0I54) · [Reject](https://openreview.net/forum?id=dCi1PXcCQT&noteId=qPZtXkIL9x)

## How much does a difference in strings tell us?

The authors want to know whether changing the precision of expert weights changes a generated trajectory more than restarting the server does. On the same GLM-5.2 checkpoint they compare the source FP8 path to online NVFP4 experts on eight B200s with greedy decoding. They fix the prompts, prefix of interest and decision rule in advance, counterbalance order, disable radix caching and CUDA graphs, and generate four fresh replicas per path on 64 controls. Bootstrap resampling uses prompts, preserving dependence between the many pairs sharing a trajectory (pp. 2–4 and Appendix A).

There is a useful interpretation of Eq. 6 (p. 3). For independent runs on a given prompt, let p and q be distributions over exact prefixes. Expected cross-path mismatch is one minus their inner product. Subtracting the mean within-path mismatch leaves half the squared Euclidean distance between p and q. This describes separation of distributions over strings. A different space character can count for as much as a different final action. The statistic can also be small for two disjoint but very diffuse distributions. Its scale depends on repeatability.

At 256 tokens both measured control floors are zero. The paths disagree on 63 of 64 prompts (Table 2, p. 4), up from half at 32 tokens. Any earlier mismatch persists under the prefix definition. Rising cumulative disagreement alone cannot show that the consequences of the initial difference grow. Replaying both anchors for 24 *selected divergent* prompts yields 1,965 top-choice flips over 47,426 scored positions (pp. 5–6, Appendix C). That establishes local ranking differences under aligned contexts, with selection precluding a population incidence estimate.

## What the reviews ask of a diagnostic

[PcEG](https://openreview.net/forum?id=dCi1PXcCQT&noteId=zfp7NGoMfD) credits the controls and offers to reconsider if the difference changes tool use or agent behavior. They also ask for independent models and reasoning benchmarks. [1pnX](https://openreview.net/forum?id=dCi1PXcCQT&noteId=d2xGFgqcsW) questions the limited use of the hardware budget and wants mechanism and reproducibility evidence. The listed configuration and manifests on pp. 4 and 6 are a starting point. A single comparison bundles the numerical representation with the kernels implementing it.

[JCLr](https://openreview.net/forum?id=dCi1PXcCQT&noteId=a5eMa2mA3S) questions why reproducing exact text should be a normal quality target and finds the terminology obscures that issue. Their summary overstates endpoint agreement. Across 256 examples, the paired accuracy difference is +1.95 percentage points with a 95% interval from −1.95 to +5.86. No equivalence margin was tested. Appendix B also reports that 51.17% versus 59.77% hit the length cap.

The [chair](https://openreview.net/forum?id=dCi1PXcCQT&noteId=BtSA5F0I54) mentions mock tools, a rebuttal, and incomplete supplementary material. The archived eight pages contain no such tool experiment, and no response note is available here. Those additions cannot be audited from this record. The [decision](https://openreview.net/forum?id=dCi1PXcCQT&noteId=qPZtXkIL9x) is rejection.

## What survives

Exact disagreement has a direct use in deterministic replay audits. To study ordinary deployment, pair the string test with a second endpoint such as the parsed action and its arguments. Report the fraction of changed strings leading to changed actions and the fraction of changed actions leading to changed outcomes. That tells a reader which discrepancy merits investigation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PcEG](https://openreview.net/forum?id=dCi1PXcCQT&noteId=zfp7NGoMfD) | 60 | substantive | Conditions reassessment on divergence changing a practical action. Requests a behavioral endpoint beyond text disagreement. |
| [1pnX](https://openreview.net/forum?id=dCi1PXcCQT&noteId=d2xGFgqcsW) | 50 | mixed | Asks for mechanism and reproducibility but overlooks some supplied setup details. Hardware availability alone says little about adequacy. |
| [JCLr](https://openreview.net/forum?id=dCi1PXcCQT&noteId=a5eMa2mA3S) | 60 | mixed | Questions exact text as the deployment objective. The summary overstates the endpoint while identifying a useful scope question. |

<!-- checked pages=1-8 reviews=all discussion=all -->
