# BASE-Q — Bias and Asymmetric Scaling Enhanced Rotational Quantization for Large Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=hZEp4WvoX7#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=hZEp4WvoX7) · [Chair](https://openreview.net/forum?id=hZEp4WvoX7&noteId=XJIbAneCM2) · [Reject](https://openreview.net/forum?id=hZEp4WvoX7&noteId=JCAC8aS7ta)

## A useful intervention survives a faulty energy argument

BASE-Q tests whether a shared residual rotation still needs end-to-end learning once each transformer block can compensate for residual errors. Equations 13–16 fix the residual rotation, learn a local value rotation, subtract channel biases before activation quantization and adjust the clipping range and scale. Section 5 describes 128 WikiText samples, three epochs of paired scaling, GPTQ, then five epochs of local corrections. The [authors](https://openreview.net/forum?id=hZEp4WvoX7&noteId=zDewrX3f12) report roughly ten hours for 70B on one A800. Appendix E discloses author LLM support for brainstorming, prose and organization.

**The strongest result is a substitution test.** With the corrections active, Table 5 reports Qwen2.5-3B perplexities of 10.43, 10.43 and 10.44 for standard, random and learned choices. Table 4 shows a large gain at the bias step on this model (54.38 to 13.59) versus 6.18 to 6.12 on Llama-2-7B. The main and appendix Qwen rows disagree on the final result (58.93 accuracy and 10.43 perplexity in Table 1 versus 58.13 and 10.83 in Table 9). Treat the scale of the recovery as more reliable than the exact aggregate.

## What is actually lost at the clipping threshold?

[fJor](https://openreview.net/forum?id=hZEp4WvoX7&noteId=S9YnYe1AKx) presses on Equations 7–10, the noise distribution, baselines and novelty. The [noise answer](https://openreview.net/forum?id=hZEp4WvoX7&noteId=O2FW3nKbQP) motivates approximately Gaussian marginal errors after mixing many independent components. Orthogonality preserves isotropic covariance but cannot turn a bounded uniform vector into an exact Gaussian.

Check Equation 8 separately. For a unit normal Z and threshold 2.2, the expected squared value on the two tails is indeed about 18.39% of total energy. Symmetric clipping **retains** 2.2² times the tail probability. Subtract that and the energy reduction is 4.93%. Mean squared clipping error, the expectation of the squared excess beyond threshold, is only .63% before rounding. Distinguish these three quantities before prescribing compensation.

[i5oe](https://openreview.net/forum?id=hZEp4WvoX7&noteId=MF0RdiDLqC) catches a missing inverse scale. The [reply](https://openreview.net/forum?id=hZEp4WvoX7&noteId=XUWxxNgAxg) confirms the paired inverse belongs in Equation 14, though it is still absent in the extracted expression, and explains why the extra gain in Equation 15 is deliberately unpaired.

[gCv9](https://openreview.net/forum?id=hZEp4WvoX7&noteId=MyXBJ7XnaY) asks whether flexible local maps already solve the problem. The [new FlatQuant test](https://openreview.net/forum?id=hZEp4WvoX7&noteId=gn23mxXOwA) reports **5.79 with and without** the added corrections. This narrows the case for their use to settings where the more flexible transformation is too costly. The [timing and initialization reply](https://openreview.net/forum?id=hZEp4WvoX7&noteId=kHPvllYQTo) separates Triton fusion from the CUTLASS multiplication and tests Equation 12 for paired scaling on four blocks. It does not validate the clipping-energy argument.

[cUMP](https://openreview.net/forum?id=hZEp4WvoX7&noteId=mY6ku4jH8W) obtains [calibration, activation-only NVFP4 and DFRot comparisons](https://openreview.net/forum?id=hZEp4WvoX7&noteId=LCXp2TDc5O) and [MMLU](https://openreview.net/forum?id=hZEp4WvoX7&noteId=zDewrX3f12). The proposed comparison to rotated OmniQuant and prior fused shifting remains open. [Distinguishing SpinQuant](https://openreview.net/forum?id=hZEp4WvoX7&noteId=aUF9z0FIXz) addresses a narrower question. [fJor keeps the score](https://openreview.net/forum?id=hZEp4WvoX7&noteId=92S5LGf7jm) despite the [authors’ interpretation](https://openreview.net/forum?id=hZEp4WvoX7&noteId=wXwdXPLYsQ). The [chair](https://openreview.net/forum?id=hZEp4WvoX7&noteId=XJIbAneCM2) explicitly prioritizes the broader comparison over the [final conceptual defense](https://openreview.net/forum?id=hZEp4WvoX7&noteId=L19GfNRwR4).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [i5oe](https://openreview.net/forum?id=hZEp4WvoX7&noteId=MF0RdiDLqC) | 70 | substantive | Finds the missing inverse and distinguishes transferable kernel optimizations from algorithm gains. Initially conflates asymmetric quantization with the unpaired gain. |
| [fJor](https://openreview.net/forum?id=hZEp4WvoX7&noteId=S9YnYe1AKx) | 70 | substantive | Questions the change of noise distribution and returns to broaden the prior-work comparison. Initially misattributes blockwise training to SpinQuant. |
| [cUMP](https://openreview.net/forum?id=hZEp4WvoX7&noteId=mY6ku4jH8W) | 60 | substantive | Names a concrete combined baseline and a prior bias technique. Requests several evaluations without specifying what outcome would distinguish the mechanism. |
| [gCv9](https://openreview.net/forum?id=hZEp4WvoX7&noteId=MyXBJ7XnaY) | 70 | substantive | Suggests the local-transform substitution and asks what is fused and timed. The favorable theoretical assessment misses the difference between tail energy and error. |

<!-- checked pages=1-20 reviews=all discussion=all -->
