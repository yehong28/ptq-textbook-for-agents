# How to Get Spiking LLMs? A Dual ANN-to-SNN Conversion with Layer-Wise Calibration
Coverage | Paper: archived extracted text pp. 1–20 of 20 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=nzkObUsajY) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=nzkObUsajY&noteId=Dch16qmBad)

## Where quantization stops predicting spiking error

The authors want to convert an existing language model without first training a special source ANN. [Sections 3.2–3.4, pp. 5–7](https://openreview.net/pdf?id=nzkObUsajY#page=5) use PrefixQuant as an intermediate target. A neuron adds an offset αθ to the current, emits a bounded integer count s, subtracts sθ from its membrane potential and reports a signed count s − α. Holding weights fixed, the authors fit thresholds and initial potentials to match the source layer's outputs summed over spiking time. This separates a useful optimization target from the much stronger claim that a quantized layer and its spiking implementation are interchangeable.

[Table 2, p. 8](https://openreview.net/pdf?id=nzkObUsajY#page=8) gives the strongest control. At W6A6 on LLaMA-2-7B a one-step conversion reproduces PrefixQuant's 5.76 perplexity and 68.70 average accuracy. At two steps the uncalibrated model falls to 12.42 and 59.99, then recovers to 7.39 and 67.65. At eight steps the corresponding shift is 319.36 to 12.03 and 39.82 to 66.03. On LLaMA-3-8B even after calibration the eight-step result is 18.93 against 6.90. Verify DuQuant before using its rank. Both models have identical results for all five tasks despite different perplexities. [Tables 3–4, p. 9](https://openreview.net/pdf?id=nzkObUsajY#page=9) make the tradeoff concrete. At two steps on 7B the default 0.107K fitted parameters per layer beat 202.375M weight parameters on accuracy (67.65 vs 66.39) and lose on perplexity (7.39 vs 6.37). Group size 16 yields 6.89 and 67.03 with 1.559K parameters.

### A test missing even from the favorable review

[Theorems 1–2](https://openreview.net/pdf?id=nzkObUsajY#page=5) need a precise quantifier. [Appendix D, pp. 13–15](https://openreview.net/pdf?id=nzkObUsajY#page=13) separates trajectories staying in the same low, middle or high current regime. Membership of each current in some interval permits switching. To test that reading, take two bits, L = 1, T = 3, θ = λ = 1, initial potential 1/2 and α = 2/3. Currents (−2, 0, 2) sum to zero but give raw counts (0, 0, 1), hence signed total −1. Reversing the sequence gives (1, 1, 0) and signed total zero. The common-regime claim escapes this example. Remark 1 also introduces a separate mismatch. The six-bit ceiling construction at T = 2, 4 or 8 gives LT = 64 against the required 63.

[Figure 3 and Theorem 3](https://openreview.net/pdf?id=nzkObUsajY#page=7) need two more checks. Subtracting two squared distances from the ANN leaves a cross term between quantization and timing errors. Directly measure the discrepancy from the QANN under current permutations at identical code range. Also specify the input domain for [Appendix E's propagation bound](https://openreview.net/pdf?id=nzkObUsajY#page=16). A quantizer with jumps cannot obey a finite global Lipschitz constant on arbitrary continuous inputs across thresholds.

## Reading the objections

- [jzES](https://openreview.net/forum?id=nzkObUsajY&noteId=OGTkOUhwLP) identifies prior calibration, multilevel firing and QANN conversion, asks for SpikeZIP-TF and energy comparisons, and disputes novelty. The calibration and comparison requests merit work. Section 3.2.2 already cites burst and multilevel firing. There is no basis here to infer concealment. [Appendix G, pp. 19–20](https://openreview.net/pdf?id=nzkObUsajY#page=19) also describes attention products and differences of cumulative nonlinear outputs. An implementer still needs an initial output convention for Softmax, whose value at zero is uniform, and a streaming schedule for the cross-time terms in Eq. 36.
- [VqZM](https://openreview.net/forum?id=nzkObUsajY&noteId=5K31PZpp9Z) asks what the calibration optimizer costs and which hardware can host the graded spikes and the model. Avoiding a tailored source training run is supported. The optimization is explicit and the proposed backpropagation procedure is the reviewer's conjecture.
- [pCuY](https://openreview.net/forum?id=nzkObUsajY&noteId=GmEYRbYQEi) credits the proof but asks about nonuniform levels, SwiGLU and binary emulation cost. [S5K6](https://openreview.net/forum?id=nzkObUsajY&noteId=n1wwWTXbTe) adds family transfer and signed activations. Equation 10 addresses sign digitally. [Appendix F, Eqs. 21–30](https://openreview.net/pdf?id=nzkObUsajY#page=18) writes a signed output as a sum of nonnegative binary counts. The offset stream mentioned afterward would need explicit subtraction and the raw count would need the shifted current. Count both streams and the L substeps per step in a hardware comparison.

The [chair](https://openreview.net/forum?id=nzkObUsajY&noteId=6MyV7uVaLF) records no reply and carries these objections forward. [Appendix A](https://openreview.net/pdf?id=nzkObUsajY#page=12) concerns author use of language assistance. It supplies no reviewer disclosure.

**Textbook verdict.** Preserve the small calibration intervention and the timing counterexample. Hold claims about edge deployment until a matched-quality joules-per-token comparison includes nonlinear recomputation, signed offsets, memory traffic and latency against the original quantized model. The reported A100 task scores cannot settle that comparison.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [jzES](https://openreview.net/forum?id=nzkObUsajY&noteId=OGTkOUhwLP) | 60 | mixed | Tracks several distinct prior methods and a relevant comparison. Overlooks Appendix G and imputes intent without evidence. |
| [VqZM](https://openreview.net/forum?id=nzkObUsajY&noteId=5K31PZpp9Z) | 60 | substantive | Separates source training from calibration costs and asks how graded firing fits target hardware. The proposed optimizer is speculative. |
| [pCuY](https://openreview.net/forum?id=nzkObUsajY&noteId=GmEYRbYQEi) | 60 | mixed | Identifies a specific expansion of neuron and time resources. Accepts the signed equivalence without checking its range. |
| [S5K6](https://openreview.net/forum?id=nzkObUsajY&noteId=n1wwWTXbTe) | 50 | mixed | Asks about negative activations and real throughput but conflates the raw count with the shifted output. |

<!-- checked pages=1-20 reviews=all discussion=all -->
