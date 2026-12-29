# SpikeZIP — Compressing Spiking Neural Network with Paths-Ensemble Training for Optimized Pareto-front Performance

Coverage | Paper: pp. 1–13, all extracted text including references. Section 4 refers to an experimental setup appendix absent from the 13-page manuscript, also flagged by dRSY. Figure and table OCR on pp. 5 and 7–10 is partly garbled | Reviews: 5/5 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · u438df0Uce](https://openreview.net/pdf?id=u438df0Uce) · [Reject](https://openreview.net/forum?id=u438df0Uce&noteId=AiANDKShmN)

## Three different stopping times

SpikeZIP aims to improve early accuracy while guaranteeing eventual equivalence to a **modified and retrained** network. [Sections 3.1–3.4](https://openreview.net/pdf?id=u438df0Uce#page=4) replace max pooling, reroute residual additions, train shared weights with multiple quantized activation paths and separate normalization statistics, then convert only the main path. The default levels 8, 4 and 2 share a scaled step size. [Section 3.5](https://openreview.net/pdf?id=u438df0Uce#page=6) folds batch normalization, initializes a half-threshold potential and matches accumulated spikes to clipped rounding under a finite input and bias schedule.

There are three clocks. Input stops at n. Spikes can continue until equilibrium. Accuracy can peak earlier, as [Table 3 and footnote 4](https://openreview.net/pdf?id=u438df0Uce#page=7) explicitly say. The theorem targets the second time. The headline picks the third. For ImageNet ResNet-34 the reported peak is 74.21 at step 11 versus Offset's 74.14 at 16. At a common step 16 SpikeZIP is down to 73.91. The fall does not refute equilibrium equivalence. It does narrow the performance claim. Also, cutting 16 steps to 11 saves 31.25%, despite the text's 33.3%.

## What each report tests

- [DNQJ, 3](https://openreview.net/forum?id=u438df0Uce&noteId=jmdQtp8mqJ) appreciates the path design and presentation but questions novelty against SpikeZIP-TF, SEW and group neurons. Requests a one-path analysis, flags missing table symbols, possible MS-ResNet step mismatch and encoding terminology. The consequential question is what arithmetic the first convolution after a residual addition actually performs. [The reviewer reports no exchange](https://openreview.net/forum?id=u438df0Uce&noteId=nMSBDhmMq0). The cited external step count is unverified here.
- [o14M, 3](https://openreview.net/forum?id=u438df0Uce&noteId=YkRL27EJCc) points out that moving an addition after spike generation can produce multivalued signals. Distinguish preserving a sum from preserving the binary event interface. The report asks about Δv, temporal versus analog equivalence in [Table 2](https://openreview.net/pdf?id=u438df0Uce#page=3), prior residual designs and the choice and sharing of three paths. A working algebraic conversion still needs an event implementation.
- [8YNX, 3](https://openreview.net/forum?id=u438df0Uce&noteId=Pxr4eA4mGw) values equivalence and energy potential, seeks reproducible path training, a standard QAT comparator, explicit assumptions, broader architectures and device evidence. Some requests overlap [the conditions on p. 2](https://openreview.net/pdf?id=u438df0Uce#page=2), Table 4 and Figure 6. [Table 7 and Figure 7](https://openreview.net/pdf?id=u438df0Uce#page=10) combine a neuron-level power analysis with model-level estimates based on assumed costs per operation. They leave actual device latency and system energy open.
- [dRSY, 3](https://openreview.net/forum?id=u438df0Uce&noteId=qNcd6lBOVk) asks exactly where the proof enters the performance result, challenges the attribution of a residual L1 discrepancy of 0.5 to GPU arithmetic in [Figure 5](https://openreview.net/pdf?id=u438df0Uce#page=8), requests separate ANN and QANN references, tracer costs, alternative neurons, prior precision ensembles and path composition. The P versus PR switch has a partial explanation in footnote 3, since VGG has no residual branch. The [invitation to respond](https://openreview.net/forum?id=u438df0Uce&noteId=eXtIZHLWVK) receives no archived answer.
- [eFF1, 6](https://openreview.net/forum?id=u438df0Uce&noteId=xcFFnCwegQ) sees the proof and ImageNet results as strengths while pointing to earlier exits, transformers and video. [Figure 6](https://openreview.net/pdf?id=u438df0Uce#page=9) already separates path training and rerouting. Comparing adaptive exits to fixed time budgets still requires the distribution of steps at matched accuracy.

The [chair](https://openreview.net/forum?id=u438df0Uce&noteId=AY8rqiUxIK) acknowledges the positive assessment of equivalence, records four 3s and a 6 and confirms no author discussion. Missing setup details remain open.

## A decisive small audit

Record per image the last input, last spike, first exact activation match and predictions at a preregistered horizon. Repeat with high-precision accumulation, matching rounding at half steps. Compare one and three paths at equal training compute, matching teacher and normalization. Count signed events and multivalued residual operations separately. This splits exactness, fast decisions and energy into claims that can fail independently.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer DNQJ](https://openreview.net/forum?id=u438df0Uce&noteId=jmdQtp8mqJ) | 70 | substantive | Traces a possible uncharged convolution and inspects references and table marks. Some external comparisons remain unverified. |
| [Reviewer o14M](https://openreview.net/forum?id=u438df0Uce&noteId=YkRL27EJCc) | 70 | substantive | Identifies a specific change in the datatype at the residual boundary and compares encoding assumptions. Does not quantify its impact. |
| [Reviewer 8YNX](https://openreview.net/forum?id=u438df0Uce&noteId=Pxr4eA4mGw) | 50 | mixed | Calls for a hardware check and a clean QAT control, while several requested descriptions already appear in part. |
| [Reviewer dRSY](https://openreview.net/forum?id=u438df0Uce&noteId=qNcd6lBOVk) | 70 | substantive | Cross-checks the horizon reversal, missing appendix and finite precision explanation. Misses the reason for a variant change on VGG. |
| [Reviewer eFF1](https://openreview.net/forum?id=u438df0Uce&noteId=xcFFnCwegQ) | 60 | mixed | Names an early-exit comparator and challenges the latency claim. Does not align the exit policies or address existing component ablations. |

<!-- checked pages=1-13 reviews=all discussion=all -->
