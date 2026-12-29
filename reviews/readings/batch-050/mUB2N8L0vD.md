# Taming Massive Activations and Preconditioning Weights — GSR-Guided Quantization for W4A4

Coverage | Paper: pp. 1–15, all extracted text including references, through Algorithms 1–2 and Appendix D. Some equation layouts in the extraction are scrambled | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · mUB2N8L0vD](https://openreview.net/pdf?id=mUB2N8L0vD) · [Reject](https://openreview.net/forum?id=mUB2N8L0vD&noteId=rwk97EBch6)

## Is the ratio measuring what we quantize?

FRTQ proposes grid spacing divided by within-row standard deviation as a common measure of quantization difficulty. [Sections 4.2–5.1, pp. 4–6](https://openreview.net/pdf?id=mUB2N8L0vD#page=5) first target equal-magnitude signed activations with five orthogonal fitting passes before 100 DFRot updates. A high-precision truncated SVD branch then takes weight energy out of the INT4 residual. Greedy changes to the left factor aim to shrink the residual peak even at the cost of larger residual energy. The rotation uses one 2,048-token sequence, GPTQ another calibration budget of 128 sequences. [Appendix D](https://openreview.net/pdf?id=mUB2N8L0vD#page=15) discloses LLM help with writing and small conversion scripts.

[Tables 1–2, p. 7](https://openreview.net/pdf?id=mUB2N8L0vD#page=7) support a qualified gain. LLaMA-2 70B W4A4KV4 rises from 67.54 to 68.79 over DFRot. On LLaMA-3 8B, uniform preconditioning, adding SVD and tuning SVD move accuracy from 63.64 to 64.03 to 63.54 to 64.23. Perplexity worsens slightly on the last step. The relevant question is whether GSR can pick the best intervention prospectively.

## Where the reviews help

- [eAW1](https://openreview.net/forum?id=mUB2N8L0vD&noteId=9yCdhCmze1) liked the unified metric and asked about Laplace dependence, other architectures, runtime, mixed precision and origins of massive activations. The [reply](https://openreview.net/forum?id=mUB2N8L0vD&noteId=TiwbevHhD5) invokes the more general fine-grid argument and reports up to about 10% overhead with dequantization before multiplication. [Appendix A.2](https://openreview.net/pdf?id=mUB2N8L0vD#page=13) uses a continuous density and infinite grid. Symmetry and finite variance alone as stated in the reply would allow point masses exactly on grid points. Deployment, other families and origins remain incompletely tested.
- [LRtm](https://openreview.net/forum?id=mUB2N8L0vD&noteId=9mtAJ4Iq2l) challenges the classification of SpinQuant and OSTQuant as QAT and asks what advantage remains where the proposed method loses. Also flags overloaded notation, presentation, FlatQuant, Qwen, reasoning and runtime. [Authors](https://openreview.net/forum?id=mUB2N8L0vD&noteId=uzebY1GHgZ) concede both alternatives are PTQ, define the RMSNorm rotation and shift the advantage to avoiding backpropagation. This supersedes their characterization in the reply to eAW1. For LLaMA-3 70B KV16, 67.45 versus OSTQuant’s 72.21 is material. Compare calibration cost at a target score.
- [Un2c](https://openreview.net/forum?id=mUB2N8L0vD&noteId=gfZy3aN2jT) identifies the sampling mismatch in [Figure 1](https://openreview.net/pdf?id=mUB2N8L0vD#page=4). Pooled pre-RMSNorm activations and one layer-zero query matrix cannot establish the law at deployed linear inputs. The [reply](https://openreview.net/forum?id=mUB2N8L0vD&noteId=Zyv8joxG5L) promises deeper and better-labeled plots and a DuQuant comparison matched on KV, grouping, data and harness. Neither result appears here.
- [Vz2p](https://openreview.net/forum?id=mUB2N8L0vD&noteId=WVZaZzAP1j) also asks about FlatQuant, runtime, memory, reasoning and the rotation symbol. The [response](https://openreview.net/forum?id=mUB2N8L0vD&noteId=FzjwYF9lcl) adds LLaMA-3 8B MMLU of 56.27 versus 56.24 for DFRot and 54.33 for Hadamard, plus about ten minutes offline on H20. This near tie leaves little evidence for extra reasoning benefit. Calling the method compatible with FlatQuant leaves a simple combined test open.

The [chair](https://openreview.net/forum?id=mUB2N8L0vD&noteId=q3Yih4cURl) emphasizes missing comparisons, small gains and clarity. Only LRtm and Vz2p explicitly name FlatQuant here, despite the chair’s varying counts. The remark attributed to eAW1 about accepting rejection is absent from the archived review.

## Two cheap consistency checks

[Eq. 1](https://openreview.net/pdf?id=mUB2N8L0vD#page=4) defines r as range divided by 15σ. For any nonconstant row of length d, the squared range is at most twice the sum of squared deviations from its mean. Thus r ≤ √(2d)/15. [Table 3](https://openreview.net/pdf?id=mUB2N8L0vD#page=8) reports 101.88 at initialization for LLaMA-2 70B. This would require at least 1.16 million entries per row under that definition. Check whether the table reports range divided by σ before the grid factor, and reconcile RMS versus centered deviation before fitting a slope.

[Algorithm 2, p. 14](https://openreview.net/pdf?id=mUB2N8L0vD#page=14) as extracted has a negative coefficient update and subtracts that update’s projection from the residual. For a peak 10, target 2, nonzero direction and step one, the proposed peak becomes 18. The acceptance test would reject it. Verify the signs against the implementation with one synthetic row. This is a reproducibility warning, independent of the reported performance.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer eAW1](https://openreview.net/forum?id=mUB2N8L0vD&noteId=9yCdhCmze1) | 50 | mixed | Identifies missing timings and distribution assumptions but initially treats fusion and negligible overhead as established. |
| [Reviewer LRtm](https://openreview.net/forum?id=mUB2N8L0vD&noteId=9mtAJ4Iq2l) | 70 | substantive | Challenges the training label with consequences for how to compare losses and cost. No matched run supplied. |
| [Reviewer Un2c](https://openreview.net/forum?id=mUB2N8L0vD&noteId=gfZy3aN2jT) | 70 | substantive | Pinpoints two distinct sampling mismatches and specifies controlled DuQuant settings. No estimate of the resulting bias. |
| [Reviewer Vz2p](https://openreview.net/forum?id=mUB2N8L0vD&noteId=WVZaZzAP1j) | 60 | substantive | Asks for direct deployment evidence and reasoning transfer, eliciting an informative near tie. Limited mechanism analysis. |

<!-- checked pages=1-15 reviews=all discussion=all -->
