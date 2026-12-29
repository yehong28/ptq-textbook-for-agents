# Ternova — Adaptive Low-Rank Post-Training Ternarization for Large Language Models

Coverage | Paper: pp. 1–45, all extracted text including references, through Table 9. Additional experiments appear only in reviews and chair report | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · hP1yMU1rEj](https://openreview.net/pdf?id=hP1yMU1rEj) · [Accept](https://openreview.net/forum?id=hP1yMU1rEj&noteId=9TXfcL78Y5)

## What gets an extra bit?

The aim is a small, executable ternary representation without a dense correction branch. [Sections 3.1–3.3, pp. 3–7](https://openreview.net/pdf?id=hP1yMU1rEj#page=3) build two ternary factors with three scale vectors. The authors apply diagonal activation and output-gradient weighting, initialize via SVD, alternate continuous updates with scaled ternary projection, then anneal signs and masks. After rank allocation they distill the teacher into scales and sparse adjacent changes of state. [Appendix A.4.1, p. 38](https://openreview.net/pdf?id=hP1yMU1rEj#page=38) specifies a 2.0-bit probe, 16-component blocks and 256 refinement steps. This involves substantial post-training fitting.

[Appendix A.3, pp. 32–37](https://openreview.net/pdf?id=hP1yMU1rEj#page=32) uses compressed block linear layers as denominator. [Eq. 166, p. 37](https://openreview.net/pdf?id=hP1yMU1rEj#page=37) counts packed factors at five trits per byte and three BF16 scales per corresponding dimension. The reported 1.59 bits per original weight excludes embeddings and head. [Table 1, p. 8](https://openreview.net/pdf?id=hP1yMU1rEj#page=8) gives seven-task averages of 74.62 versus 75.97 BF16 on Qwen3.5-27B but 60.97 versus 72.51 on LLaMA-3-8B. The small deficit is model dependent. [Table 7, p. 42](https://openreview.net/pdf?id=hP1yMU1rEj#page=42) usefully holds mixed ranks fixed. On Qwen3.5-9B the score goes from 60.79 to 64.21 with scales alone, 63.09 with topology alone and 66.15 together.

## Three different comparisons

- [vn7S](https://openreview.net/forum?id=hP1yMU1rEj&noteId=njzjLraiyy) credits the matched DBF+PV comparison, questions fitting time and actual storage across ablations, and asks which kernels, batch sizes and prefill or decode lengths support [Fig. 3, p. 9](https://openreview.net/pdf?id=hP1yMU1rEj#page=9). QAT points use roughly 1.03–1.04 bits. Table 2's HumanEval decline from 78.05 to 49.36 demands generation settings and limits capability claims. The reviewer also flags an average. Recomputing [Table 5, p. 40](https://openreview.net/pdf?id=hP1yMU1rEj#page=40) finds Qwen3-14B STBLLM at 40.45 from seven printed entries versus 40.88 shown. The Ternova rows agree within rounding.
- [uNiN](https://openreview.net/forum?id=hP1yMU1rEj&noteId=asUaGWY4Ki) appreciates the curvature approximation, Gram computation and controlled state transitions. Two tests differ. Add contemporary ternary competitors, especially on reasoning. Also give binary and ternary codes the same optimizer and bytes, allowing binary more rank. [Table 6, p. 42](https://openreview.net/pdf?id=hP1yMU1rEj#page=42) compares full pipelines at equal storage, improving Qwen3.5-9B from 64.05 to 66.15. It changes the recipe along with the alphabet.
- [TsFb](https://openreview.net/forum?id=hP1yMU1rEj&noteId=A2SvmEM5Ra) describes a later, matched binary comparison from 64.12 to 66.15, perplexity 11.12 to 10.17 and batch-four decode 17.60 to 14.92 ms. That convinced the reviewer on representation. Their weak reject turns on rank allocation. Individual deletions measured at high rank may be poor estimates of joint deletions at lower rank. The reviewer also reports pre-refinement work rising from 3.3 to 7.8 GPU-hours. [Table 4, p. 9](https://openreview.net/pdf?id=hP1yMU1rEj#page=9) gives uniform ranks 56.88 versus adaptive 66.15 at equal storage, leaving equal fitting time uncertain.

The [chair](https://openreview.net/forum?id=hP1yMU1rEj&noteId=Tq6WE3DVWF) credits added comparisons and likewise emphasizes the unresolved allocation test. The official decision is accept. No rebuttal text is archived here. The later Tables 8 and 13 cited in discussion cannot be verified in this copy, whose [Table 8, p. 44](https://openreview.net/pdf?id=hP1yMU1rEj#page=44) summarizes rank statistics.

## Test the actual decision

[Equations 77–85, p. 28](https://openreview.net/pdf?id=hP1yMU1rEj#page=28) refit surviving coefficients against the probe. [Eq. 92, p. 29](https://openreview.net/pdf?id=hP1yMU1rEj#page=29) sums those individual estimates. Two nearly identical components can each replace the other. Losing both can be expensive. Near deployment rank, remove each candidate block intact, refit and compare predicted and measured orderings. Measure the extra damage of picking the predicted cheapest block over the true cheapest. Repeat with an equally long uniform fit. A useful compressed model can survive both tests even if its allocation explanation fails.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vn7S](https://openreview.net/forum?id=hP1yMU1rEj&noteId=njzjLraiyy) | 70 | substantive | Cross-references the DBF ablation and matched storage against the still unspecified fitting and execution budgets. |
| [uNiN](https://openreview.net/forum?id=hP1yMU1rEj&noteId=asUaGWY4Ki) | 60 | substantive | Identifies named ternary competitors and a distinct matched binary test. No direct reproduction. |
| [TsFb](https://openreview.net/forum?id=hP1yMU1rEj&noteId=A2SvmEM5Ra) | 70 | substantive | Separates the evidence for representation from the concern about adding individual deletion scores. Later results are reported indirectly. |

<!-- checked pages=1-45 reviews=all discussion=all -->
