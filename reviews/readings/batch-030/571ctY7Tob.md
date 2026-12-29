# Events Are Not Unit Tokens — Learning Threshold-Consistent Representations for Event Cameras

Coverage | Paper: pp. 1–14, all extracted text including references, through Appendix D. The chair mentions rebuttal experiments absent from the notes | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 571ctY7Tob](https://openreview.net/pdf?id=571ctY7Tob) · [Reject](https://openreview.net/forum?id=571ctY7Tob&noteId=QLOFPqSAoX)

## Did preprocessing already guarantee the advertised property?

An event sensor emits more events for the same underlying change at a finer threshold. [Sections 3.2–3.3](https://openreview.net/pdf?id=571ctY7Tob#page=4) multiply binned counts by the local threshold relative to nominal. Each pixel and polarity evolves independently before a spatial network reads final, average and cumulative features. The local update contracts toward a learned target exponentially in contrast mass. The [semigroup proof](https://openreview.net/pdf?id=571ctY7Tob#page=11) correctly shows that two successive contrast steps equal one step of the summed magnitude. [Appendix C](https://openreview.net/pdf?id=571ctY7Tob#page=14) explicitly holds mass per bin and temporal relaxation fixed. Nothing here guarantees identical mass per bin when physically triggering the sensor again. The [quantization bound](https://openreview.net/pdf?id=571ctY7Tob#page=12) allows up to a threshold quantum of residual error per monotone interval under its residual assumptions.

[Table 1](https://openreview.net/pdf?id=571ctY7Tob#page=6) shows zero error for mechanical refinement but a stream discrepancy of 553 between mechanical splitting and resimulation. The authors hold trajectory, image and split fixed while triggering events anew. This paired design is valuable even if the architecture claim fails. [Table 3](https://openreview.net/pdf?id=571ctY7Tob#page=8) gives substantially lower relative embedding drift, 0.215 versus 0.738 for augmented Count-GRU. Worst accuracy edges ahead 19.06 to 18.97 but mean across the four shifts trails 38.16 to 38.86. [Table 4](https://openreview.net/pdf?id=571ctY7Tob#page=9) extends to six shifts and reverses the mean by 0.03 point. Augmentation has already seen two of the shifts. The polarity result, 44.00 against at most 33.89, is a larger effect worth separating from these close aggregate comparisons.

## What the reviewers isolate

- [ZVEV](https://openreview.net/forum?id=571ctY7Tob&noteId=3mEb00X5RR) values the pairing but asks for sensor recordings or an independently documented simulator, standard event representations, tasks beyond classification and matched capacities. A more consequential input question is whether the method receives true pixel and polarity threshold fields at test time. Perturbing a supplied threshold estimate uniformly by 20% on a fixed stream in §4.6 leaves accuracy within 0.41 point. It does not reproduce an unknown, spatially structured calibration error.
- [9xjd](https://openreview.net/forum?id=571ctY7Tob&noteId=O963PgoriU) connects earlier calibration, pixel-local exponential filtering and simulator generalization to a sharp objection. With events summed *before* the network, every deterministic update sees identical input for any mass-preserving within-bin split, even a quadratic rule lacking the semigroup property. The proof still matters for applying successive increments directly. The benchmark has yet to isolate this benefit. Mass-GRU and global flow also change locality or architecture. The reviewer proposes calibrated integration with the same spatial encoder and asks for recordings.
- [ZAJ2](https://openreview.net/forum?id=571ctY7Tob&noteId=xI1v37gUZa) likes the physical formulation and asks whether a normalized intensity sequence would suffice, how continuous time and stochastic events affect the argument, and which simulator and trajectories produced the results. The broad assertion about absent comparisons overlooks the custom baselines. The proof establishes commutation among disjoint local updates before mixing, leaving arbitrary spatial operations outside its scope.

## Evidence gap and transferable test

The [chair](https://openreview.net/forum?id=571ctY7Tob&noteId=fn60ONSL8K) reports additional rebuttal experiments showing no clear advantage over simpler calibrated representations, and no real-sensor verification. No author response or experimental details appear in this archive. [Page 10](https://openreview.net/pdf?id=571ctY7Tob#page=10) promises reproducibility materials and discloses author AI use for language polishing.

First find the earliest transformation that makes two inputs identical. Then feed the same binned mass to a calibrated integrator, a learned update without the algebraic constraint and the proposed flow, matching summaries and readout. Separately compare sequential subdivisions with relaxation applied once. If only the latter test distinguishes the flow, preserve the mathematical guarantee for that execution mode and withhold causal credit for the binned classifier.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer ZVEV](https://openreview.net/forum?id=571ctY7Tob&noteId=3mEb00X5RR) | 60 | substantive | Separates uniform calibration noise from unknown spatial threshold fields. No direct check of the simulator implementation. |
| [Reviewer 9xjd](https://openreview.net/forum?id=571ctY7Tob&noteId=O963PgoriU) | 70 | substantive | Constructs a counterexample to necessity by tracing binning before learning and proposes a specific shared-encoder control. Equivalence to calibration alone remains unproven. |
| [Reviewer ZAJ2](https://openreview.net/forum?id=571ctY7Tob&noteId=xI1v37gUZa) | 60 | mixed | Links the intensity-sequence alternative to stochastic event generation and requests simulator provenance. Overlooks the actual custom comparisons. |

<!-- checked pages=1-14 reviews=all discussion=all -->
