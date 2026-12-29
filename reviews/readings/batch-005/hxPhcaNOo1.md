# A Unified Hessian-Guided Framework for Post-Training Quantization

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=hxPhcaNOo1#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=hxPhcaNOo1) · [Chair](https://openreview.net/forum?id=hxPhcaNOo1&noteId=fAP8fkLLPu) · [Reject](https://openreview.net/forum?id=hxPhcaNOo1&noteId=UJH1kK880P)

## What does a shared objective establish?

A weight perturbation alone misses the effect of rounding activations. HZ-PTQ expands output KL around a linear layer’s unperturbed **output**, where both errors appear. It replaces the full Fisher by a Kronecker product over tokens and features (pp. 3–4, Eqs. 2–6). It then balances transformed gradient norms, applies a Hadamard rotation, selects scales during rounding compensation and calibrates activation clipping (pp. 5–6). Appendix A (pp. 13–15) assumes centered independent rounding noise with negligible clipping for the transform derivation. Appendix B omits clipping optimization in small blocks. The unity here is a source of sensitivity estimates. The algorithm makes decisions in stages.

[sShg](https://openreview.net/forum?id=hxPhcaNOo1&noteId=lzEnMuthWV) suspected Figure 1’s correlation was built into optimization. [The authors clarify](https://openreview.net/forum?id=hxPhcaNOo1&noteId=oO0NZgrsy3) that it uses plain min-max round-to-nearest. They also distinguish dynamic token scales from one offline clipping factor per quantizer and acknowledge a missing expectation in Eq. 4. The [follow-up](https://openreview.net/forum?id=hxPhcaNOo1&noteId=TVj8ax7uek) promises consideration. Retain the reviewer’s caution about broad superiority. Tables 2–3 (p. 7) show consistent perplexity wins but exceptions in common-sense accuracy. In Table 4 (p. 8), replacing the Hessian estimate even edges the full method on both Qwen3-8B means.

## Correlation, numerical prediction and attribution

[RSWV](https://openreview.net/forum?id=hxPhcaNOo1&noteId=kJSn8y2vT0) asked about rank-one assumptions, larger models, other formats, calibration cost and the separation of weight and activation effects. The [general reply](https://openreview.net/forum?id=hxPhcaNOo1&noteId=ixXvbMvTIP) reports correlations with downstream KL of 0.97–0.99 at W4A4 and 0.71 at W2A8. Splitting the error leaves the reported correlations unchanged. On Llama-1B the method takes 158 minutes and 32 GB versus 127 minutes and 25 GB for FlatQuant plus GPTQ. The [lower-bit comparisons](https://openreview.net/forum?id=hxPhcaNOo1&noteId=GyWI4iMNVW) use one seed. Other number formats remain prospective.

[RSWV maintained the rating](https://openreview.net/forum?id=hxPhcaNOo1&noteId=5PrvGPjSUY) because preserving correlation of the sum does little to validate its parts. The [subsequent response](https://openreview.net/forum?id=hxPhcaNOo1&noteId=ZvI51YvmtV) adds Qwen3-14B and absolute errors. In one W3A3 down projection, splitting raises absolute error from 2.20 to 13.76 against KL 198.37. Both beat the weight-only Fisher’s error of 159.44. To test attribution, independently switch weight and activation quantization on and off in the same layer. Measure each isolated loss and subtract their sum from the joint loss. Compare that interaction with the size of the candidate differences the optimizer must resolve.

## Is the proposed decision order necessary?

[QtFL](https://openreview.net/forum?id=hxPhcaNOo1&noteId=42vO1HXn85) identifies a second distinction. Eq. 12 optimizes gradient terms, whereas Eq. 11 also contains ranges. [Table D in the reply](https://openreview.net/forum?id=hxPhcaNOo1&noteId=Konzr8qHA7) finds lower factorized Fisher error than CAT despite higher ordinary squared error on Llama-1B. This shows a useful tradeoff among tested transforms and leaves optimality open.

[c3mG](https://openreview.net/forum?id=hxPhcaNOo1&noteId=HniTFSWrI4) requested differentiation from YAQA, component effects and justification of the order. The [response](https://openreview.net/forum?id=hxPhcaNOo1&noteId=BxeTcMiyde) extends weight-only curvature to activation decisions, cites the ablations and acknowledges a sign error that vanishes at the KL minimum. [c3mG accepted the distinction](https://openreview.net/forum?id=hxPhcaNOo1&noteId=GqI4eJJTKo) but maintained the rating. The [last reply](https://openreview.net/forum?id=hxPhcaNOo1&noteId=RE1KTx0nUx) explains how a noise model lets them choose the transform before discrete rounding. A useful test would revisit that choice once after observing actual rounding and clipping. The [chair](https://openreview.net/forum?id=hxPhcaNOo1&noteId=fAP8fkLLPu) reports an even split and favors rejection over unresolved approximation and sequencing questions.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [QtFL](https://openreview.net/forum?id=hxPhcaNOo1&noteId=42vO1HXn85) | 70 | substantive | Compares the terms in consecutive objectives and identifies the omitted range factor. Directly checkable in the formulas. |
| [c3mG](https://openreview.net/forum?id=hxPhcaNOo1&noteId=HniTFSWrI4) | 70 | substantive | Requests separation from YAQA and returns to what dependence on quantization error means after the explanation. |
| [RSWV](https://openreview.net/forum?id=hxPhcaNOo1&noteId=kJSn8y2vT0) | 60 | substantive | Questions the rank-one approximation and how to separate activation from weight effects. The acknowledgment adds limited process evidence. |
| [sShg](https://openreview.net/forum?id=hxPhcaNOo1&noteId=lzEnMuthWV) | 60 | mixed | Tests whether the correlation was built into optimization. The authors identify an ordinary rounding control that limits this objection. |

<!-- checked pages=1-16 reviews=all discussion=all -->
