# NAQ — Nonlinearity-Aware Quantization

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix C, Table 9. Plots are represented by extracted captions and numerical appendices | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · EWiWMoynco](https://openreview.net/pdf?id=EWiWMoynco) · [Reject](https://openreview.net/forum?id=EWiWMoynco&noteId=cQZZTLUmC6)

## Pay once to decide which products to pay for twice

NAQ uses the local slope of a nonlinearity to motivate a runtime choice. [Equations 2–6](https://openreview.net/pdf?id=EWiWMoynco#page=4) describe sensitivity to perturbations entering an activation or a softmax. [Sections 3.1–3.3](https://openreview.net/pdf?id=EWiWMoynco#page=7) first evaluate the relevant products at low precision. The FC rule uses the quantized product before bias to decide which outputs require a second pass. Attention uses two thresholds involving an individual exponential and their row sum. [Appendix A](https://openreview.net/pdf?id=EWiWMoynco#page=13) explains why simply stopping on a negative partial sum is unreliable with signed inputs and non-ReLU activations.

[Sections 4–4.2](https://openreview.net/pdf?id=EWiWMoynco#page=8) use INT4 for the first pass and count baseline operations displaced. For GPTQ weights the baseline arithmetic is FP16, while PTQ4ViT uses INT8. The [29% and 10% maxima](https://openreview.net/pdf?id=EWiWMoynco#page=10) refer to estimated arithmetic energy savings under these different denominators. The authors acknowledge a longer critical path and dependence on future hardware.

## Four unresolved tests

- [Uw9k](https://openreview.net/forum?id=EWiWMoynco&noteId=LQZeUp0Zvy) asks for the derivation of the INT4 cost, conditional dispatch overhead, input range, how sparsity helps, and compounding over depth. The first FC in an MLP designates the projection before its activation. It need not mean only the first transformer block, as the reviewer suspects. Report coverage by block and actual clipping rates under the input range of 4, then intervene in each block and all together.
- [FhZz](https://openreview.net/forum?id=EWiWMoynco&noteId=N7ERJsvcrf) asks if the proxy predicts the gradient, whether one threshold crossing forces a whole operation back to high precision, and how much room remains against an eight-bit baseline. They blur the FC product rule and attention rule. The underlying distinction matters. Element selection can save many scalar products but spare few tiles. Compute selected elements, active tiles and measured work separately.
- [HQ5k](https://openreview.net/forum?id=EWiWMoynco&noteId=pZqknxeqXN) values dynamic choice and wants a portable threshold procedure, new models, mixed bit pairs and a credible execution path. The appendix sweeps configurations without establishing how to pick one before seeing the test results. [OPT-125M, Table 3](https://openreview.net/pdf?id=EWiWMoynco#page=16) reaches .626 avoided work with perplexity 33.09 versus .587 at 30.04. Choose the admissible degradation first and freeze the policy on calibration data.
- [GAVm](https://openreview.net/forum?id=EWiWMoynco&noteId=zVMdRcqPp5) follows storage, rereads and masks through the second pass and explains why memory-bound decoding might erase savings. The review's FP32 framing and one additional DRAM transaction per selected element are unnecessary assumptions. GPTQ already has compressed weights and a fused implementation could reuse data. Profile both reuse and spill cases, including packing and mask traffic. The [chair](https://openreview.net/forum?id=EWiWMoynco&noteId=PvI1mSJsBi) records no response and describes uniformly negative feedback. Uw9k's 5 was more tentative than the other three 3s. [Decision](https://openreview.net/forum?id=EWiWMoynco&noteId=cQZZTLUmC6) was rejection.

## Two cheap checks before building hardware

First reconcile the attention rule. [Section 3.2](https://openreview.net/pdf?id=EWiWMoynco#page=7) keeps a low-precision result if a positive exponential is at most the attention threshold. [Table 4](https://openreview.net/pdf?id=EWiWMoynco#page=17) lists only nonpositive thresholds yet reports positive fractions retained. Clarify whether these thresholds apply to logits. Then add a constant to every score in a row. The exact softmax and Jacobian stay fixed. Separate thresholds on raw exponentials and their sum can change decisions. Measure actual output error and mask changes under these shifts before attributing gains to sensitivity.

Second, let f be the targeted fraction of baseline arithmetic, s the avoided fraction within it and r the low-to-high cost ratio. The first pass always runs. Gross savings are f(s − r). Using [Section 2.4](https://openreview.net/pdf?id=EWiWMoynco#page=5), s must exceed .065/.23 ≈ 28% against INT8 or .065/1.5 ≈ 4% against FP16 just to break even before overhead. With identical hardware costs and all other work held equal, reject the energy claim if incremental traffic and scheduling consume that margin. The quality-versus-recomputation result remains useful.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Uw9k](https://openreview.net/forum?id=EWiWMoynco&noteId=LQZeUp0Zvy) | 70 | substantive | Queries the exact INT4 extrapolation, branch and layer coverage. May mistake the first projection in each block for the first block alone. |
| [Reviewer FhZz](https://openreview.net/forum?id=EWiWMoynco&noteId=N7ERJsvcrf) | 60 | substantive | Separates scalar decisions from the scope of recomputation and asks for proxy validation. Conflates the two predictors. |
| [Reviewer HQ5k](https://openreview.net/forum?id=EWiWMoynco&noteId=pZqknxeqXN) | 50 | mixed | Practical threshold selection and alternative bit pairs matter. The report gives little analysis of the existing sweeps. |
| [Reviewer GAVm](https://openreview.net/forum?id=EWiWMoynco&noteId=zVMdRcqPp5) | 70 | substantive | Traces weights and masks across the second pass and identifies a memory-bound regime. Assumes more DRAM transactions than the algorithm guarantees. |

<!-- checked pages=1-22 reviews=all discussion=all -->
