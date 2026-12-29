# COMPRESS FOR RECOVERABILITY: STREAMED COUPLED CORRECTIONS FOR MOE EXPERTS
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 3 author responses, 3 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=xP0AsDPofp) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=xP0AsDPofp&noteId=FP9RXEeqwO)

The archived paper calls the method Delta-MoE. Its central question is which compressor leaves the least damage **after** spending a limited host-transfer budget. The most informative review experiment changed the calibration of the competing method.

## Which error can the system repair?

[Equations 1–9](https://openreview.net/pdf?id=xP0AsDPofp#page=3) couple the gate and up rows and down column of a SwiGLU channel. On the GPU, the resident model supplies mean squared intermediate activations over the tokens routed to an expert in one forward pass. Together with residual norms they rank channels. The selected host triplets let the system recompute the nonlinear activation and replace that channel's output. With shared coordinates and exact residuals substitution is exact. The NF4 bank adds error. Layer-wide allocation can vary the count per expert at fixed total volume.

[Equation 10](https://openreview.net/pdf?id=xP0AsDPofp#page=4) minimizes remaining squared output error over sets of **at most** K corrections under fixed input and routing. A chosen additional correction can break cancellation. The optimum can always leave it unused. [Appendix A](https://openreview.net/pdf?id=xP0AsDPofp#page=14) bounds ranking by exact correction energies if cross terms are controlled on both ranked and optimal tails. The authors measure only part of that premise. The implemented proxy captures median 70% and 54% of per-record oracle energy on original states at 2-to-1 and 4-to-1 merging [Table 16](https://openreview.net/pdf?id=xP0AsDPofp#page=23).

[Figure 3](https://openreview.net/pdf?id=xP0AsDPofp#page=8) makes the productive point. RegMean raises the uncorrected eight-task diagnostic from .3822 to .4774 over averaging, but much of this gain sits in channels that will be replaced. Corrected scores are .6440 and .6491. Across nine bases, [Tables 8–9](https://openreview.net/pdf?id=xP0AsDPofp#page=18) give stronger rank association with corrected scores for bare accuracy (.81, including two approximated values) than proxy tail (.63). The tail misses deleted experts and much of distillation's benefit.

## A stronger mechanism test and a weaker headline

[Section 3](https://openreview.net/pdf?id=xP0AsDPofp#page=5) explicitly discloses that the record shared by teacher-forced tokens allows later activations to influence earlier corrections despite causal attention. Generated answers avoid future references. Patched likelihood and perplexity diagnostics in the manuscript need separate treatment.

* [dF1o](https://openreview.net/forum?id=xP0AsDPofp&noteId=8860V12sOo) asked for causal coupled versus projection-wise controls, missing generation cells and explanation of the Mixtral gap. The [response](https://openreview.net/forum?id=xP0AsDPofp&noteId=rFVHK8ecXO) reports 32,946 documents per arm. The [Table 4](https://openreview.net/pdf?id=xP0AsDPofp#page=8) advantages of 5.25, 4.12 and 5.95 points on three merged bases become 3.79, 2.53 and 4.78 with causal batched selection and 1.19, 1.47 and 2.49 with separate examples. Letting every token select alone gives −.9 points at 2× for roughly ten times as many records. Generated answers comparing these two granularities remain open. The missing pruning-plus-allocation GSM8K cell is .224, below fixed-width .292. Patched pruning gives .034 MATH and .235 IFEval. [dF1o accepted both repairs](https://openreview.net/forum?id=xP0AsDPofp&noteId=Dsbm7GDTb7) while questioning practical consistency.
* [TXTu](https://openreview.net/forum?id=xP0AsDPofp&noteId=eGaNrg6xXK) pressed on cache comparisons, permutation alignment and **in-domain REAP calibration**. [Authors](https://openreview.net/forum?id=xP0AsDPofp&noteId=SjRvqt5o4a) report optimal permutation removes only 4.7% of pair-difference energy. Recomputing the bare 16× pruning list with chat-formatted GSM8K training prompts instead of C4 changes GSM8K from .156 to .806. They give .418 for the same problems as plain text. MATH-500 rises from .024 to .456 and IFEval from .224 to .510. The streamed model scores .832 reference or .810 fused on GSM8K, .484 MATH and .599 IFEval. Recalibrated pruning uses zero streamed corrections but loses 4.8 points on Avg8. No patched run on this improved list or causal perplexity rerun is supplied. [TXTu raised soundness and kept rating 2](https://openreview.net/forum?id=xP0AsDPofp&noteId=Tw5Xvqcriq).
* [jZGY](https://openreview.net/forum?id=xP0AsDPofp&noteId=7701ZMMu7X) also sought the missing BF16 references and clearer presentation. [Authors](https://openreview.net/forum?id=xP0AsDPofp&noteId=NfzzN4UDWc) added .520 MATH and .599 IFEval, acknowledged inconsistent titles and narrowed transfer claims. On [Mixtral](https://openreview.net/pdf?id=xP0AsDPofp#page=7), 16× generation rises from zero to .222 against .606 BF16. Eight versus 128 experts per layer remains a hypothesis. [jZGY](https://openreview.net/forum?id=xP0AsDPofp&noteId=jjdhS1wA0P) retained reservations. The [chair](https://openreview.net/forum?id=xP0AsDPofp&noteId=BArZTSOsWn) credited the causal repair and emphasized the revised baseline and generality.

## Textbook correction

Separate recoverable error from calibration mismatch. Cross domain and prompt template independently, then give every calibrated pruning list the same correction opportunities. Price the alternative cache. At 3.63 GB resident expert weights plus a 15.4 GB host bank for merged corrections, [Table 13](https://openreview.net/pdf?id=xP0AsDPofp#page=21) estimates 302 MB per token in single-stream decode at width 256 versus 18.6 for cached QTIP, but 2.05 versus 3.07 in 2k prefill before adding 6.25% patch scales. These are trace comparisons. [Table 12](https://openreview.net/pdf?id=xP0AsDPofp#page=20) uses different implementations and cannot establish serving speed against the cache.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [dF1o](https://openreview.net/forum?id=xP0AsDPofp&noteId=8860V12sOo) | 70 | substantive | Revisits the practical advantage in light of the revised pruning result and Mixtral, distinguishing causal validity from transfer. |
| [TXTu](https://openreview.net/forum?id=xP0AsDPofp&noteId=eGaNrg6xXK) | 80 | substantive | Requests in-domain recalibration and a memory-matched alternative, then revises soundness while explaining why the smaller practical gain still matters. |
| [jZGY](https://openreview.net/forum?id=xP0AsDPofp&noteId=7701ZMMu7X) | 60 | substantive | Identifies missing full-precision scores. A broad concern about robustness remains after the new results, with limited detail. |

<!-- checked pages=1-23 reviews=all discussion=all -->
