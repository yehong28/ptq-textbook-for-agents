# STEPQuant — When and Where Errors Matter in Delta-Rule Recurrent State Quantization

Coverage | Paper: pp. 1–26, all extracted text including references and appendices. Several graph labels are garbled, with values recoverable from text or tables | Reviews: 3/3 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · OoetS6pSkM](https://openreview.net/pdf?id=OoetS6pSkM) · [Accept](https://openreview.net/forum?id=OoetS6pSkM&noteId=MNhhas7vmu)

## Why an error that decays can still matter

A fixed recurrent state costs memory for every concurrent request. The authors compress this persistent state between tokens. Each token reads the newly updated floating-point state before it is packed. Under *identical* inputs and gates, [Proposition 1](https://openreview.net/pdf?id=OoetS6pSkM#page=3) gives accumulated error Eₜ = AₜEₜ₋₁ + εₜ. The transition need never amplify an isolated error for repeated rounding to matter. [Appendix A.2](https://openreview.net/pdf?id=OoetS6pSkM#page=14) explicitly retains cross terms for multiple injections. The analysis does not assume that two free generations continue to see the same inputs.

[Sections 3–4](https://openreview.net/pdf?id=OoetS6pSkM#page=4) approximate persistence using mean log gate retention. Multiply estimated distortion by a sum of squared retention factors, assign bits offline, and protect a few high-risk units in FP16. Units are Qwen heads or Kimi key rows. At each write, adapt separate row and column scales, favoring rows with greater expected squared contribution to the next read. The [allocation details](https://openreview.net/pdf?id=OoetS6pSkM#page=15) matter for causal interpretation. Qwen distortion already incorporates spatial sensitivity, and Kimi candidate errors come from the spatial codec.

A revealing experiment predates review. [Appendix B.1](https://openreview.net/pdf?id=OoetS6pSkM#page=16) introduces the same single error at update 256 and stops rounding on both paths. Substituting the reference state *only inside the Delta residual* actually increases summed squared output error by 26.82× for INT6 on four Qwen traces. This removes the model’s opportunity to correct its own error. A reference that shares one branch’s internal computations can suppress precisely the feedback under study.

## The review tests

[KuKx](https://openreview.net/forum?id=OoetS6pSkM&noteId=rcwrhAeSKY) praised implemented systems results and asked for two constant-score controls. [The reply](https://openreview.net/forum?id=OoetS6pSkM&noteId=PzYu8sdiNB) fixes pivots and the quantizer in the temporal-only arm. Removing lifetime weighting drops the three-task six-bit Qwen mean from 75.63 to 44.73, Kimi from 58.91 to 52.56. In the spatial-only arm, neutralizing row impact drops four-bit means from 73.95 to 66.00 and 38.89 to 31.97. These are component effects in isolation. [Matching Q-Mamba’s allocation and pivots](https://openreview.net/forum?id=OoetS6pSkM&noteId=PKP5MkXAVF) narrows Qwen’s six-bit gap from 8.56 to 2.23 points. [Authors supplied effective storage, RULER, LongBench-E and Mamba2](https://openreview.net/forum?id=OoetS6pSkM&noteId=NDqBRoEQHq). Mamba2 is tested on perplexity only. Long prompts can be processed with native prefill and a single boundary pack, a distinct stress from repeated compressed writes. [KuKx explicitly found the concerns addressed](https://openreview.net/forum?id=OoetS6pSkM&noteId=qX4LzXFABL) and [authors acknowledged](https://openreview.net/forum?id=OoetS6pSkM&noteId=jR7vUIcnLU).

[7wxT](https://openreview.net/forum?id=OoetS6pSkM&noteId=wBzJbKHVVm) requested cross-row interaction, independent axes, architecture transfer and longer horizons. [Signed cross-row terms](https://openreview.net/forum?id=OoetS6pSkM&noteId=HMkrXSPJAK) contribute at most 3% in magnitude to the expected total at 1,024 steps. Cancellation could obscure large individual errors. [Uniform six-bit Qwen ablations](https://openreview.net/forum?id=OoetS6pSkM&noteId=q0Ao6Trw32) give 38.63 row only, 45.52 column only, 78.42 jointly and 80.19 with weighting. The same reply shows a limit to transfer. On the 35B-A3B expert model, six bits reach 71.03 versus FP32 at 70.16, but four bits fall to 54.09. [Long replay and calibration](https://openreview.net/forum?id=OoetS6pSkM&noteId=17kF87Uwmj) distinguish decay of a single injection from the slope under repeated writes. Keep the textbook’s 4.2% relative late error and 0.00018 versus 0.058 excess-NLL slopes per 1K separate. The claimed maximum calibration variation of 0.012 nats fits deviations from the reference, but Kimi’s full range is 0.0326 − 0.0131 = 0.0195. GitHub calibration retains 91.3% of Kimi bit assignments yet only 56.8% pivot overlap.

[92zZ](https://openreview.net/forum?id=OoetS6pSkM&noteId=VQtwiEW7s0) questioned the indirect [DAMP comparison](https://openreview.net/pdf?id=OoetS6pSkM#page=26) and spotted a capacity figure exceeding the stated four GPUs. [The reimplementation](https://openreview.net/forum?id=OoetS6pSkM&noteId=741RyJrfpT) reaches 80.88 at 9.875 bits on Qwen versus 33.93 for an adapted 6.375-bit version. STEPQuant achieves 80.59 at roughly 6.36 bits. [The memory clarification](https://openreview.net/forum?id=OoetS6pSkM&noteId=fPCx8Ta1QM) separates eight-GPU W4 reserved capacity with five slots per request (68.7% savings) from four-GPU BF16 measured peak with one slot (178.40 to 125.99 GiB, 29.4%). [Table F7](https://openreview.net/pdf?id=OoetS6pSkM#page=25) measures fixed-batch decode throughput. The 20.53% Qwen gain at batch 512 excludes prefill.

## What survives

Following [discussion reminders](https://openreview.net/forum?id=OoetS6pSkM&noteId=U2IInN6urF) [from the chair](https://openreview.net/forum?id=OoetS6pSkM&noteId=Ran292M0QC), [the recommendation](https://openreview.net/forum?id=OoetS6pSkM&noteId=kkhGno52eM) records three weak accepts. For a new recurrent method, distinguish memory reserved, bytes touched per step and tokens required per answer. [Appendix E.3](https://openreview.net/pdf?id=OoetS6pSkM#page=22) shows why. Four-bit Qwen state with W4 weights costs only 0.34 mean accuracy points but increases mean generation length by 31.6%. A per-token speedup has to cover that extra work before users finish sooner.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [92zZ](https://openreview.net/forum?id=OoetS6pSkM&noteId=VQtwiEW7s0) | 70 | substantive | Cross-checks claimed memory against four devices and identifies the missing direct DAMP comparison. |
| [7wxT](https://openreview.net/forum?id=OoetS6pSkM&noteId=wBzJbKHVVm) | 60 | substantive | Asks about signed cross-row effects and how to disentangle the axes. Evidence for the numerical size comes from the authors. |
| [KuKx](https://openreview.net/forum?id=OoetS6pSkM&noteId=rcwrhAeSKY) | 70 | substantive | Proposes two constant-score controls that leave distinct parts of the scheduling strategy active. |

<!-- checked pages=1-26 reviews=all discussion=all -->
