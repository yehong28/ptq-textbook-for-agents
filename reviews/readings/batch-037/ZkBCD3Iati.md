# Topological Path Signatures under Physical Micro-Fractures — Pareto-Optimal Battery Degradation Estimation on Edge Microcontrollers

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZkBCD3Iati#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ZkBCD3Iati) · [Chair](https://openreview.net/forum?id=ZkBCD3Iati&noteId=K6ed3c6vDP) · [Reject](https://openreview.net/forum?id=ZkBCD3Iati&noteId=XLsaGNZILd)

## A small vector can be expensive to produce

RIIS-MicroBurst estimates degradation or faults from incomplete battery records. It represents voltage, current, temperature and sampling interval as a path. It accumulates increments and their interactions, weights selected signed areas and normalizes features by degree. A calibration rule selects a 10- or 90-coordinate log-signature and Ridge or ElasticNet readout. The MLP headline results come from a separate option outside Algorithm 1 (pp. 3–6, 18).

Table 1 (p. 7) reports a HUST error of 0.068 versus 0.079 for LSTM in the table’s scaled units, but IVST log-scale error of 0.356 versus 0.334. On p. 9, removing the physical weights helps on HUST and costs 2.32 percentage points of balanced accuracy on the CH fault ablation. These observations make fixed-width geometry interesting even if its claimed deployment advantage disappears.

## What the reviewers checked

[jfCj](https://openreview.net/forum?id=ZkBCD3Iati&noteId=0n8eL5wLf9) requests the complete feature cost, streaming baselines, alignment between implementation and paper, corruption assumptions, split protocol and target definitions. Appendix F (pp. 15–16) describes datasets but leaves cell or vehicle separation unclear and calls the fleet endpoint odometer degradation. That leaves open both leakage between related windows and whether the endpoint measures capacity.

[Syee](https://openreview.net/forum?id=ZkBCD3Iati&noteId=2Jie0JaLOW) locates two decisive boundaries. The theorem on p. 17 preserves an unchanged path under monotone changes to its traversal. Deleting the corner of a triangle changes its area. Changing an input coordinate that encodes time intervals can also change the path. Neither intervention is covered by the theorem. Additionally, the p. 20 depth-four routine fills its last 80 slots with zeros pending release, and the pp. 22–23 operation counter only hooks linear and normalization layers. The manuscript supplies Appendix H, but its code cannot reproduce fourth-order features. Streaming recurrence need only retain the current state and properly masked keys receive no attention weight. Treating baseline caching and padding failures as inevitable biases the comparison.

[7Xfo](https://openreview.net/forum?id=ZkBCD3Iati&noteId=Tg3JVd00GZ) asks how representative the 10 mV resolution and burst losses are, suggests isolating temperature effects and wants timing on a real device. The review conflates health with charge and interprets some telemetry disruptions as material fractures. Temperature is an input, but the requested sensitivity experiment is missing.

## What survives the accounting correction?

The [chair](https://openreview.net/forum?id=ZkBCD3Iati&noteId=K6ed3c6vDP) describes a rebuttal and a favorable reviewer update absent from both archived note files. According to the chair, including extraction exceeds the stated 100,000-operation budget and timing remains estimated. No corrected total is available here. The decision is rejection. A fair comparison would process the same raw records on the same microcontroller and measure peak live storage, cycles and error by record length. Tables 2–3 (pp. 8, 14) mix modeled device storage with host allocations and cannot establish the advertised 4,900× to 57,000× savings.

Page 10 discloses AI use for grammar, formatting and simulated adversarial peer review.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [jfCj](https://openreview.net/forum?id=ZkBCD3Iati&noteId=0n8eL5wLf9) | 50 | substantive | Identifies missing extraction costs and split details. The implementation concern is left at a general level. |
| [Syee](https://openreview.net/forum?id=ZkBCD3Iati&noteId=2Jie0JaLOW) | 70 | substantive | Checks exactly which dimensions the extractor populates, which layers the counter sees and what the invariance theorem covers. No independent device measurements are provided. |
| [7Xfo](https://openreview.net/forum?id=ZkBCD3Iati&noteId=Tg3JVd00GZ) | 60 | mixed | Proposes contrasting reliable buses and finer sensor resolutions and checks device evidence. Conflates charge with health and accepts the claimed speedup too readily. |

<!-- checked pages=1-23 reviews=all discussion=all -->
