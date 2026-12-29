# Selective Coarse-Layer Discrete Distillation for Continual EEG Pretraining
Coverage | Paper: archived extracted text pp. 1–25 of 25 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 4 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=R1yyxR3kIQ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=dO7ukTMKd4)

## What did the consumer actually receive?

[Equations 1–4](https://openreview.net/pdf?id=R1yyxR3kIQ#page=4) describe a residual EEG tokenizer whose first index picks a coarse atom and whose subsequent indices code residuals. Freezing the tables leaves the encoder free to cross boundaries. In the [five-stage screen](https://openreview.net/pdf?id=R1yyxR3kIQ#page=6) 85.4% of coarse assignments still change under that intervention. CAP-CL instead uses the previous tokenizer's hard coarse indices as targets on both replay and current waveforms. Both branches retain the ordinary training losses at every depth. The current tokenizer is then frozen for 800 supervised updates to a readout and task heads using the emitted codes, with head rehearsal for replay methods [Algorithms 1–3](https://openreview.net/pdf?id=R1yyxR3kIQ#page=15).

[Tables 2–4](https://openreview.net/pdf?id=R1yyxR3kIQ#page=7) report mean final balanced accuracy over 21 tasks of 0.421 against 0.401 when removing only the added loss. [Table 14](https://openreview.net/pdf?id=R1yyxR3kIQ#page=24) gives a paired difference of 0.020 and 95% interval [0.015, 0.025] across five seeds. Adding fine-layer penalties hurts both at fixed total weight and at fixed coarse weight. An initial teacher cuts cumulative coarse flips from 0.876 to 0.568 yet reduces accuracy to **0.412**, correcting the abstract's 0.402. [Tables 12–13](https://openreview.net/pdf?id=R1yyxR3kIQ#page=23) preserve the final ranking for two more orders but initial-teacher feature distillation leads on backward transfer in the abrupt order.

## The correction matters more than the margin

[Table 5](https://openreview.net/pdf?id=R1yyxR3kIQ#page=9) fixes a shared lookup table while training the consumer. CAP-CL retains a 0.419 to 0.397 lead over all-layer distillation. Table 6 purported to freeze the consumer itself while replacing the tokenizer, showing smaller immediate degradation despite more flips than all-layer. **Discard the latter result.** In the [answer to pue3](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=9PPVBZnLoW) the authors say the available diagnostic sends waveform patches directly into the autoregressive backbone, bypassing the tokenizer. They removed the quantitative result in revision. This directly defeats a claim of backward compatibility. It concerns the diagnostic specifically. The main readout is documented separately as consuming indices.

[ypoF](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=MGxNsuP8F8) challenged this very divide between deployed and retrained consumers, near-zero forgetting, cost, lack of mechanism, narrow splits, short updates, tuning and missing pretrained and scratch baselines. The [reply](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=5qwnNV8ESk) confirms the native foundation references had no replay or head rehearsal, the memory cap permits 20,480 prior trials, and the pooled reference wins at equal total tokenizer steps. Appendix I's heading is stranded on [page 22](https://openreview.net/pdf?id=R1yyxR3kIQ#page=22) but its seed table is present on page 24. The [follow-up](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=5eGzhtZp9g) tracks the bypass disclosed in another thread, retains the paired effect and lists outstanding tests including longer updates, fixed memory, strong forgetting, an additional tokenizer and DACT.

[Srf1](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=v4FaAxZruh) cross-checked Tables 7 and 8 and the erroneous diagram and abstract. The [response](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=l8OPQMkBFC) confirms Freeze-Lex fits only current labels while ER and CAP-CL sample past labels half the time after the first task. Thus equal step counts fail to isolate adaptation. Runtime, measured peak memory and a subject-disjoint evaluation remain open.

[kT5U](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=A4txJQvU2r) proposed randomizing fine indices to test whether they influence the readout at all, asked for retuning and paired intervals for teacher, scope and orders, and flagged the reversal between pooled training and transfer. The [reply](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=yrM4hAPDUE) distinguishes adapted task heads from fresh linear probes. It provides primary ER uncertainty only. [Appendix J.7](https://openreview.net/pdf?id=R1yyxR3kIQ#page=25) allows shared subjects and recordings. Jeong tests another paradigm in the same study family.

[pue3](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=CxZ6NYuudV) challenged necessity, novelty, dataset difficulty and the gap to tokenizer adaptation work. The [reply](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=9PPVBZnLoW) describes DACT's soft alignment and conditional fine reassignment versus hard targets here, with no empirical comparison. The [chair](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=8kwcV8182P) rejects on motivation, comparison parity, mechanism and practical evidence. Statistical evidence does exist for the primary paired contrast.

## Textbook consequence

Treat this as a learned-interface experiment adjacent to PTQ. Before estimating whether assignment drift hurts an existing model, hold its readout fixed, permute the actual emitted indices and verify that downstream tensors respond. Then compare coarse and fine interventions independently, first with common embeddings and then with the deployed tables. A parallel path around the quantizer can otherwise appear to demonstrate remarkable tolerance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [ypoF](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=MGxNsuP8F8) | 80 | substantive | Connects a withdrawal disclosed to a different reviewer with the original motivation and revises evidentiary weight accordingly. The primary paired effect is stronger than the characterization of a single order suggests. |
| [Srf1](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=v4FaAxZruh) | 70 | substantive | Triangulates Tables 7 and 8, the initial-teacher discrepancy and index labels, eliciting a consequential rehearsal correction. The initial praise of Table 6 no longer stands. |
| [kT5U](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=A4txJQvU2r) | 70 | substantive | Turns residual flips into a layer-randomization test and asks for pairing specific to the disputed teacher contrast. The proposed dependency test remains unrun. |
| [pue3](https://openreview.net/forum?id=R1yyxR3kIQ&noteId=CxZ6NYuudV) | 60 | substantive | Challenges the incremental value over freezing and asks why the frozen consumer behaves as reported, prompting the bypass disclosure. A mean gap alone cannot establish noise. |

<!-- checked pages=1-25 reviews=all discussion=all -->
