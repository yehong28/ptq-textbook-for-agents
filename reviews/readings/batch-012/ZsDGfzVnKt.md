# ViLo-TM: Visual-Logic Mapping from Deep CNNs to Tsetlin Machines
Coverage | Paper: archived extracted text pp. 1–22 of 22 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=ZsDGfzVnKt) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=GBq9WPAOEC)

## How much survives Boolean export?

This is an adjacent case about joint training, quantization-aware training (QAT) and discrete export. The authors want CNN features whose combinations can be inspected and later adapted with labeled examples through Tsetlin automata. In [§3, equations 2–13](https://openreview.net/pdf?id=ZsDGfzVnKt#page=3) channel-wise softmax and spatial maxima feed learned threshold pairs. A LOW predicate vetoes a positive literal and HIGH vetoes a negative one. The middle state satisfies **both**, so a clause can pass without asserting anything about that channel. Sparse routing selects at most one polarity per channel during export. Weighted soft minima train the clauses, then Boolean conjunction and integer signed votes implement them. [Appendices C–D](https://openreview.net/pdf?id=ZsDGfzVnKt#page=15) clarify that subsequent automaton updates lift the one-polarity restriction.

[Table 1 on p. 7](https://openreview.net/pdf?id=ZsDGfzVnKt#page=7) separates several notions of fidelity. On CUB, with internal-validation selection, three-run mean accuracy moves 75.92% → 75.01%. The integer front end and hard predicates already operate during QAT. The first 0.51 percentage points disappear at global routing recalibration, the remaining 0.40 at hard conjunction, and fixed-point votes add no reported loss. The implementation reproduces reference Boolean clauses and scores on all 5,794 test images. Agreement with QAT predictions is only 91.35%. Small net accuracy loss can conceal substantial changes in **which** images are classified correctly. Recognition uses 16 fractional bits for votes, while adaptation uses three-bit magnitudes.

## What the three reviewers could establish

* [zBGT](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=TdqIhFC0tQ) credits the export check and explicit resource tradeoff, then flags selection on official test accuracy for MNIST, Fashion-MNIST and both CIFAR sets. [§4.1](https://openreview.net/pdf?id=ZsDGfzVnKt#page=6) and [Appendix A](https://openreview.net/pdf?id=ZsDGfzVnKt#page=13) confirm it. The 90.15% versus 82.8% CIFAR-10 comparison requires a fresh validation-only selection run. The same review questions semantic and speed claims. [Tables 8–9](https://openreview.net/pdf?id=ZsDGfzVnKt#page=18) give part purity 0.39 when reselecting the best part on test versus 0.23 with fixed training labels. Only 0.17% of eligible positive-vote events on correct predictions have every substantive condition confirmed. This count includes unqueried conditions as unconfirmed. Only 14.1% of negative conditions were queried.
* [GCDy](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=ieNcF7AgkK) asks why incur backpropagation and a dataset-specific schedule if a primary attraction is gradient-free learning. The saving applies to later classifier adaptation. [Appendix F](https://openreview.net/pdf?id=ZsDGfzVnKt#page=21) offers partial evidence for the CUB schedule. On seed 0, standard training reaches 63.20%, delaying encoder updates gives 71.57%, and also disabling alignment and usage losses gives 75.63%. The matched frozen control reaches 69.35%. These results illuminate sensitivity to training choices. The reviewer’s simpler binary threshold control is missing.
* [6uNb](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=MWqfS9sILt) also requests validation-only CIFAR initialization and a binary control, plus human testing of predicate consistency across successes and mistakes, and a low-precision linear update baseline. The challenge is concrete. [Table 5](https://openreview.net/pdf?id=ZsDGfzVnKt#page=14) gives a linear classifier on the same CUB Boolean features 77.51% versus 75.63% for the exported model. [Tables 3 and 6](https://openreview.net/pdf?id=ZsDGfzVnKt#page=17) report CIFAR-10-C classifier adaptation from 71.69% to 74.97% without DSP blocks, with 1,000.7 KiB of mutable state and 39,747 lookup tables versus 20 KiB and 4,601 for FP32 linear updates. Cycle figures are synthesis estimates. The latter reach 74.80%. Comparing sparse inference storage with dense update state would obscure this tradeoff.

The [chair](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=HsjVDZ9NLl) centers rejection on test selection. There is no archived author reply. That issue applies to the four named initializers. The CUB conversion analysis has separate support.

## Textbook consequence

Preserve the distinction between auditable arithmetic, stable predictions, and human-readable concepts. [Peak interventions](https://openreview.net/pdf?id=ZsDGfzVnKt#page=20) knock out a clause 20.1% of the time versus 8.6% for matched control patches. Yet [Appendix E](https://openreview.net/pdf?id=ZsDGfzVnKt#page=19) reports the assigned concept present in 92.5% of LOW examples. A useful binary-versus-ternary trial would record conversion flips, the margin attributable to wildcard-only events, and whether a reader can predict a clause's response to an image edit using the proposed names.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [zBGT](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=TdqIhFC0tQ) | 70 | substantive | Locates selection using official test accuracy on multiple named datasets. This affects interpretation of deployment results. |
| [GCDy](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=ieNcF7AgkK) | 60 | substantive | Questions what remains gradient-free once the preceding training and schedule choice are charged. |
| [6uNb](https://openreview.net/forum?id=ZsDGfzVnKt&noteId=MWqfS9sILt) | 70 | substantive | Proposes validation-only initialization and audits predicate consistency on incorrect examples as well as successes. |

<!-- checked pages=1-22 reviews=all discussion=all -->
