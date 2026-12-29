# Super Floating-Point (SuFP) — Efficient To All. Multi-Region Piecewise Quantization using Scalable Bias with Hardware Optimization

Coverage | Paper: pp. 1–19, all extracted text including references, through Appendix I including the caption only for sample images | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · tth2qXY7RU](https://openreview.net/pdf?id=tth2qXY7RU) · [Reject](https://openreview.net/forum?id=tth2qXY7RU&noteId=7W8YXFYXmB)

## Where variable precision lives

[Algorithm 1, p. 5](https://openreview.net/pdf?id=tth2qXY7RU#page=5) packs three kinds of exponent and mantissa allocation into fixed eight-bit words. A five-bit bias shifts all values of a tensor. The intent is to spend most bits on resolution near zero while retaining a way to encode sparse extremes. [Algorithm 2, p. 13](https://openreview.net/pdf?id=tth2qXY7RU#page=13) greedily searches weight biases and then activation biases, using accuracy of progressively quantized networks. Reproduction needs the data and budget used for this search, separated from final test data. [Figure 4, p. 6](https://openreview.net/pdf?id=tth2qXY7RU#page=6) aligns products within a group of 16 and accumulates partial sums in BF16. Its shift by the difference between maximum and individual exponents needs reconciliation with Eq. 3 as printed.

## Reading the design through the reports

- [gb1N](https://openreview.net/forum?id=tth2qXY7RU&noteId=OzYnWkH1sF) saw a mismatch between variable allocation and an arithmetic unit provisioned for the widest mantissa. How often is each mode used, what granularity must be shared, and what scales and comparator formats are present? [The mode counts](https://openreview.net/forum?id=tth2qXY7RU&noteId=jKR7y3GgtD) span 0.004% use of mode 3 on EfficientNet-v2 to 11.74% on ResNet-18. [The authors](https://openreview.net/forum?id=tth2qXY7RU&noteId=lG2URekTFx) say the hardware allows bias per 16 values, defend a tensor bias and explain the seven-bit BSFP subwords. [They also](https://openreview.net/forum?id=tth2qXY7RU&noteId=lOp2uySKBD) correct the middle exponent baseline to −2, specify E4M3 and describe the ALU and absence of an extra high-precision scale. Table 3's footnote reverses the exponent and mantissa widths given in that reply. Frequency answers utilization. It leaves the accuracy cost of removing mode 3 unmeasured.
- [CpEu](https://openreview.net/forum?id=tth2qXY7RU&noteId=cg4Sj3L4dF) wanted comparisons beyond formats, hardware configuration and absolute numbers. [The response](https://openreview.net/forum?id=tth2qXY7RU&noteId=r5flEixkCp) adds BERT and diffusion comparisons plus raw area and power. [Table 5, p. 17](https://openreview.net/pdf?id=tth2qXY7RU#page=17) at matched throughput puts MSFP at 3485.79 µm² and 1.2051 mW versus SuFP at 3303.72 and 1.1649. These are synthesis estimates under [§4.1's 28 nm, 500 MHz setup](https://openreview.net/pdf?id=tth2qXY7RU#page=7). BSFP diffusion FID remains blank.
- [tqWQ](https://openreview.net/forum?id=tth2qXY7RU&noteId=4zNU6GdHd6) challenged the small margin over MSFP, missing component breakdown, LLM transfer and narrower variants. [New experiments](https://openreview.net/forum?id=tth2qXY7RU&noteId=7dv1mDamrZ) compare dense and sparse region errors, channel distributions and synthetic outlier robustness in [Appendices B–D, pp. 13–16](https://openreview.net/pdf?id=tth2qXY7RU#page=14). Similar channel histograms do not quantify the effect of changing bias granularity on task accuracy. [Table 4, p. 8](https://openreview.net/pdf?id=tth2qXY7RU#page=8) puts Llama 2 MMLU at 0.430 against 0.459 FP16 and 0.460 MSFP. The reply's roughly 6% is a relative loss. [The scalability argument](https://openreview.net/forum?id=tth2qXY7RU&noteId=ofer3WOOW0) predicts advantages from widening each unit instead of replicating many units, with only a fixed eight-bit implementation.

[The chair](https://openreview.net/forum?id=tth2qXY7RU&noteId=UCHbQBEyyK) judged the gains relative to related formats and inference-only scope insufficient for [acceptance](https://openreview.net/forum?id=tth2qXY7RU&noteId=7W8YXFYXmB). This does not imply a training result is mandatory for an inference contribution.

## Reusable decision

Start from the closest throughput-matched design and the relevant quality constraint. [Figure 6, p. 9](https://openreview.net/pdf?id=tth2qXY7RU#page=9) reports 9× throughput per area and 17.04× operations per watt over FP32. The MSFP comparison becomes about 1.055× and 1.035×. Test a scaled array including decoding and memory, then remove the rare mode and spend its codes on the middle region under identical search budgets. That separates the value of exceptional inputs from the convenience of the shared scale.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer gb1N](https://openreview.net/forum?id=tth2qXY7RU&noteId=OzYnWkH1sF) | 70 | substantive | Connects worst-case datapath width to actual mode frequency and catches the baseline ambiguity. One self-comparison in the question is garbled. |
| [Reviewer CpEu](https://openreview.net/forum?id=tth2qXY7RU&noteId=cg4Sj3L4dF) | 60 | mixed | Requests absolute hardware units, yielding a reproducible comparison. The alternative framework request is underspecified. |
| [Reviewer tqWQ](https://openreview.net/forum?id=tth2qXY7RU&noteId=4zNU6GdHd6) | 70 | substantive | Recomputes the closest margins and proposes targeted missing controls. The scalability objection remains untested. |

<!-- checked pages=1-19 reviews=all discussion=all -->
