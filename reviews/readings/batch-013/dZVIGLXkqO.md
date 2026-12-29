# AMS-Quant — Adaptive Mantissa Sharing for Floating-Point Quantization

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only, no archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=dZVIGLXkqO#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=dZVIGLXkqO) · [Chair](https://openreview.net/forum?id=dZVIGLXkqO&noteId=vETQeH7IsY) · [Reject](https://openreview.net/forum?id=dZVIGLXkqO&noteId=6PqZp0dvmf)

## What does a fractional bit buy?

AMS stores a group of weights with one common low mantissa bit. Starting with channelwise round-to-nearest, it leaves all other bits unchanged and chooses the low bit that minimizes the group’s squared reconstruction error (p. 5). Three six-bit weights can then occupy a single 16-bit word. For the other main layout, 64 five-bit weights use 16 words of four-bit portions and one word of shared bits. The resulting 5⅓ and 4¼ bits per weight describe the packed payload before scale overhead. Register operations restore FP16 operands for multiplication (p. 6).

Table 2 (p. 7) gives a reason to investigate this construction. Llama-3.2-3B’s three-task average moves from 63.74 at FP4 to 67.13 at FP4.25, 68.17 at FP5 and 69.12 at FP16. Yet FP4.25 still loses 4.32 points on GSM8K relative to FP16. The 3.30× FP4.25 and 2.77× FP5.33 peak speedups against FP16 are selected Qwen down-projection measurements on one unnamed GPU (Table 3 and Figure 6, pp. 8–9). Qwen3-32B supplies a kernel shape without a corresponding accuracy row.

## A better encoder for exactly the same decoder

[JbTQ](https://openreview.net/forum?id=dZVIGLXkqO&noteId=gE3PcAnenj) identifies a constraint introduced by the search itself. Once several values share a low bit, the best high bits may change. Consider scaled E2M2 inputs 1.34, 1.50, 1.50 and 1.50. Individual rounding gives 1.25 followed by three 1.50s. Forcing the shared bit to zero changes 1.25 to 1.00 while retaining the other three. Yet 1.50 also ends in zero and is closer to 1.34. A better encoder could try both low bits and, for each, independently round every weight to its nearest permitted code. With fixed scales and squared weight error this exactly minimizes the group objective, using identical packed storage. This example is a deduction from the review, with no measured downstream gain.

The same reviewer asks for constant-bit controls, perplexity, modern PTQ comparisons, explicit labeling and full-model timing. They catch a simpler error too. FP5 beats FP5.33 for speed in every reported cell, contradicting the blanket efficiency claim on p. 8.

[6cNC](https://openreview.net/forum?id=dZVIGLXkqO&noteId=cYmXkVij7J) challenges a second assumption. The best weight reconstruction can lose after multiplication by correlated inputs. They ask for activation-weighted error, stronger evidence for the distribution match in Figure 2, comparisons or combinations with GPTQ and GPFQ, and an explanation of apparent reversals with precision. [UxKM](https://openreview.net/forum?id=dZVIGLXkqO&noteId=lXuzm9R3ac) credits the packing but asks for tougher tasks, floating-point PTQ baselines, MXFP4 at matched total storage, a derivation and separation of reduced traffic from kernel implementation gains. No rebuttal appears. The [chair](https://openreview.net/forum?id=dZVIGLXkqO&noteId=vETQeH7IsY) highlights the RTN-only accuracy comparison in recommending [rejection](https://openreview.net/forum?id=dZVIGLXkqO&noteId=6PqZp0dvmf).

## What survives

The representation opens an intermediate storage choice. Compare the published encoder with constrained re-rounding first, then test the activation-weighted objective on the same layout. Those experiments isolate two independent losses before any new kernel is written.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [UxKM](https://openreview.net/forum?id=dZVIGLXkqO&noteId=lXuzm9R3ac) | 60 | substantive | Prices packing against MXFP4 at equal storage and asks to isolate the reduction. No independent task comparison. |
| [JbTQ](https://openreview.net/forum?id=dZVIGLXkqO&noteId=gE3PcAnenj) | 70 | substantive | Notices that fixing high bits before imposing shared low bits can remove the best feasible reconstruction. |
| [6cNC](https://openreview.net/forum?id=dZVIGLXkqO&noteId=cYmXkVij7J) | 70 | substantive | Challenges weight-only optimality under correlated inputs and asks for a matching activation-weighted test. |

<!-- checked pages=1-11 reviews=all discussion=all -->
