# SERDES Link Training with Edge Inference: Neural-Network Driven Discrete Optimization to Maximize Link Efficiency
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=OX4Tk43uwv) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=OX4Tk43uwv&noteId=MjfQnR0Ilh)

## An adjacent problem in learning discrete choices

The quantized object here is a receiver signal. The ML contribution is a proposed way to amortize an expensive search across operating conditions, relevant by analogy to PTQ. [Sections 2–3](https://openreview.net/pdf?id=OX4Tk43uwv#page=3) use pilot sequences to estimate which voltage–time grid points meet an error threshold for each history pattern. Choose a few shared slice levels and a lookup assignment from histories to levels. Maximize the common passing area after shifting the pattern-specific maps. A solver provides offline labels. [Sections 4–5](https://openreview.net/pdf?id=OX4Tk43uwv#page=6) train a CNN for level regression and pattern classification. Gumbel-Softmax, interpolated shifts and a product across maps let the model also train against final area, the bivariate quality metric (BQM).

Two qualifications to the teacher matter. [Algorithm 1](https://openreview.net/pdf?id=OX4Tk43uwv#page=13) contains assignment and level-count constraints, but the displayed pseudocode never constrains the objective indicators W by the selected shifts or passing masks. As printed every W can be one regardless of the assignment. This is a reproducibility gap in the specification. The actual solver may implement more. [Section 5](https://openreview.net/pdf?id=OX4Tk43uwv#page=8) also mentions timeouts. Treating all labels as certified optima would overstate both the teacher and the precision of the measured student gap.

## Where the evidence changes with difficulty

[Table 3](https://openreview.net/pdf?id=OX4Tk43uwv#page=8) gives percentage BQM errors at k = 2, 4 and 6. Standard supervised losses give 29.08, 58.27 and 37.30. Adding the area loss gives 1.35, 11.39 and 15.97. The area term alone gives 0.31, 28.83 and 25.34. The abstract's sub-2% result applies to the easiest setting. At higher k, label imitation recovers substantial accuracy even with an explicit task loss. The data description names ILP solutions for k = 2 and 4, leaving the six-level labels less clearly documented. Splitting 1,024 synthetic channels before testing on the last 74 is stronger than randomly splitting the 32 variants per channel. [Section 7](https://openreview.net/pdf?id=OX4Tk43uwv#page=9) discusses measured 18 Gbps memory-interface data with two levels on weak lanes. Generalization to harder real links remains open.

## Reading the disagreement

The [chair](https://openreview.net/forum?id=OX4Tk43uwv&noteId=OVGrEOtxT8) describes an author response and revisions, but no individual replies are archived. The current text contains some of the reported changes. These checks use that text and the chair's account.

* [cjzU, 6](https://openreview.net/forum?id=OX4Tk43uwv&noteId=TuYl6whhoO) wanted hardware cost at the actual CNN size, clearer architecture and less solver exposition. [Table 4 and Figures 7–8](https://openreview.net/pdf?id=OX4Tk43uwv#page=8) now compare roughly 120 seconds on CPU with an estimated five milliseconds at 1 GHz, budgeting 716 KB weights, 148 KB buffers and 30 KB kernels. This explains the projected 24,000× ratio. It leaves measurement, pilot sweep, switching and contention costs open. The review's own positive energy characterization exceeds the evidence.
* [ohG3, 3](https://openreview.net/forum?id=OX4Tk43uwv&noteId=DXqeIZAgbU) doubted ML originality, requested a solver reference and harder real converters, and noticed degradation as k increased. Additional synthetic results support that concern. [Section 2.1](https://openreview.net/pdf?id=OX4Tk43uwv#page=3) explicitly targets low-resolution short links. More valuable within that scope would be reference area and measured error rates on the same physical lanes for each feasible k.
* [oczn, 5](https://openreview.net/forum?id=OX4Tk43uwv&noteId=zZu81CeKB9) likened the procedure to distillation and questioned the need for on-chip adaptation, synthetic diversity and generalization. Drift motivates periodic updates. Test fixed offline settings, the CNN and a time-limited solver on held-out drift trajectories. A student can beat a timed-out incumbent or meet a deadline a solver misses. Beating a certified optimum on the identical objective is impossible.
* [8Rcv, 5](https://openreview.net/forum?id=OX4Tk43uwv&noteId=pVifGuuAik) asked about latency, memory, power and nonlinear offsets. [Appendix A.4](https://openreview.net/pdf?id=OX4Tk43uwv#page=13) correctly allows unequal levels and flexible mappings. The physical validity of vertically shifting measured maps under nonlinear response still requires a stress test. [Section 8](https://openreview.net/pdf?id=OX4Tk43uwv#page=10) leaves integration and larger nonlinearities open.

The chair judged the ML advance incremental and validation limited. For PTQ, carry over the **reversal in the best loss**. Compare teacher imitation, target loss and their mixture as the number of available precisions increases. Score feasible, discretized outputs and stratify results by certified versus timed-out labels. This would distinguish a harder optimization landscape from worsening teacher quality.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [cjzU](https://openreview.net/forum?id=OX4Tk43uwv&noteId=TuYl6whhoO) | 60 | mixed | Asked for resource comparisons and a new diagram, while treating projected efficiency as demonstrated. |
| [ohG3](https://openreview.net/forum?id=OX4Tk43uwv&noteId=DXqeIZAgbU) | 70 | substantive | Connected a measured rise in error to a harder hardware test. Larger-ADC extrapolation exceeds the intended short-link scope. |
| [oczn](https://openreview.net/forum?id=OX4Tk43uwv&noteId=zZu81CeKB9) | 60 | mixed | Questioned offline versus online use and synthetic diversity. The suggested comparison conflates runtime with beating an optimum. |
| [8Rcv](https://openreview.net/forum?id=OX4Tk43uwv&noteId=pVifGuuAik) | 60 | mixed | Raised a concrete nonlinear-offset concern, but unequal level spacing is permitted and controller deployment is projected. |

<!-- checked pages=1-17 reviews=all discussion=all -->
