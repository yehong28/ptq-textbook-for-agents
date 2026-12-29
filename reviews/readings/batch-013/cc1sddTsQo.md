# CoCaQ — Coupling of Compression and Quantization for Flexible LLM Deployment

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=cc1sddTsQo#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cc1sddTsQo) · [Chair](https://openreview.net/forum?id=cc1sddTsQo&noteId=V7eMSwVQ9V) · [Reject](https://openreview.net/forum?id=cc1sddTsQo&noteId=poX16jWPAt)

## Which candidate wins after the next operation?

A deployment budget can fall between the sizes of two integer weight precisions. CoCaQ tries to keep the higher precision by reducing rank in selected matrices. Two errors can change the best choice. A good full-precision approximation may quantize poorly. Factorization also creates a new intermediate activation whose range the original layer never had.

The default construction projects the weight into leading output-activation directions, splits singular values between the two factors to balance their Frobenius norms, and folds an orthogonal transform between them. Rotating that internal basis preserves the product in exact arithmetic while changing the values the quantizer sees. Candidate ranks are scored by output KL after quantization (pp. 5–7). There are limits to the optimization claim. The two norms in Eq. 2 sum to an upper bound on the combined output error for the weight-only expression. Algorithm 2 (p. 18) searches a sensitivity cutoff and picks the closest savings endpoint. That endpoint can undershoot required savings and need not minimize total KL under Eq. 11.

Table 8 (p. 20) isolates the ranking problem. Before quantization LEMS leads QLCA on MMLU, 44.46 to 43.83. After W3A8 it trails 35.66 to 38.46. The pre-quantization commonsense averages actually tie at 63.92, qualifying the description on p. 4.

## What the reviewers changed

[LuiB](https://openreview.net/forum?id=cc1sddTsQo&noteId=eIf5drXKwQ) asks about novelty and selection for a given budget. The authors emphasize [scoring after quantization and handling added outliers](https://openreview.net/forum?id=cc1sddTsQo&noteId=BEjItGhnKH) and [contrast sequential approaches](https://openreview.net/forum?id=cc1sddTsQo&noteId=wcOxUXVFtt). Their [selector](https://openreview.net/forum?id=cc1sddTsQo&noteId=D9j5Tj7zjJ) tests the lower neighboring bit width alone against the higher one with compression. It still needs a validation objective, a final byte count including metadata, and an evaluation of both candidates. No reply to the [reminder](https://openreview.net/forum?id=cc1sddTsQo&noteId=qo05z2bgNa) appears.

[A3vE](https://openreview.net/forum?id=cc1sddTsQo&noteId=Z9i62lTK3w), the positive reviewer, asks for setup cost, GPU timing and a tighter memory comparison. The [search](https://openreview.net/forum?id=cc1sddTsQo&noteId=qM78iWanCT) uses rank increments of 256 and takes about an hour on eight A6000s for Llama-2-7B. Reusing sensitivities costs 0.03 seconds per new ratio. The [timing reply](https://openreview.net/forum?id=cc1sddTsQo&noteId=meoc2IxAHY) acknowledges a second matrix multiply can hurt at high ranks. The [extended sweep](https://openreview.net/forum?id=cc1sddTsQo&noteId=aJcloxbfTt) is decisive. At 30% compression and W3A8, Llama scores 44.71 at 2.27 GB versus SpinQuant W2A8’s 43.13 at 2.24 GB. Qwen3-8B scores 39.44 at 4.39 GB versus 52.78 at 4.33 GB. Neither pair is exactly matched.

[9UGd](https://openreview.net/forum?id=cc1sddTsQo&noteId=wmWHpdWQH0) challenges the [novelty](https://openreview.net/forum?id=cc1sddTsQo&noteId=o6j54reWqa) of the [combination](https://openreview.net/forum?id=cc1sddTsQo&noteId=a3i2YK66rc). After the [GPU protocol](https://openreview.net/forum?id=cc1sddTsQo&noteId=9xYEf4MgvJ) and [hybrid comparisons](https://openreview.net/forum?id=cc1sddTsQo&noteId=GU7s4pYViV), the [follow-up](https://openreview.net/forum?id=cc1sddTsQo&noteId=xy10i6oJgU) insists on the option of skipping compression. The [new ranking reversal](https://openreview.net/forum?id=cc1sddTsQo&noteId=faN6wde9U7) on Qwen at 25% supports the hybrid design. Against [SpinQuant alone](https://openreview.net/forum?id=cc1sddTsQo&noteId=CJRtnZkkml), five percent compression lowers Llama W3A8 decoding from 22.74 to 22.70 ms/token. [Lighter settings](https://openreview.net/forum?id=cc1sddTsQo&noteId=atadE34V0D) can even slow Qwen.

## What survives

The [chair](https://openreview.net/forum?id=cc1sddTsQo&noteId=V7eMSwVQ9V) credits the reversal and questions the deployment choice in the [rejection](https://openreview.net/forum?id=cc1sddTsQo&noteId=poX16jWPAt). Separate the decision to add compression from how to do it. A useful next experiment would predict which intervention to use from calibration KL and measured kernel latency, then report lost accuracy against the best feasible choice on unseen model families.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [A3vE](https://openreview.net/forum?id=cc1sddTsQo&noteId=Z9i62lTK3w) | 60 | substantive | Questions setup time and matched memory alongside GPU speed. The cost breakdown comes from the authors. |
| [LuiB](https://openreview.net/forum?id=cc1sddTsQo&noteId=eIf5drXKwQ) | 60 | substantive | Asks how a deployment budget selects the configuration and where the combination adds novelty. No direct rerun. |
| [9UGd](https://openreview.net/forum?id=cc1sddTsQo&noteId=wmWHpdWQH0) | 70 | substantive | Returns to the option of skipping a compression step after the additional GPU and hybrid comparisons. |

<!-- checked pages=1-27 reviews=all discussion=all -->
