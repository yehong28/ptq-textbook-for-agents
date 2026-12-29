# Achieve Latency-Efficient Tempora-Coding Spiking LLMs via Discretization-Aware Conversion

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 19 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=zrGcuTNwu1#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=zrGcuTNwu1) · [Chair](https://openreview.net/forum?id=zrGcuTNwu1&noteId=rOPfvEg66r) · [Reject](https://openreview.net/forum?id=zrGcuTNwu1&noteId=5JHGXbaAES)

## What matching quantized accuracy can establish

An electrical spike can encode an activation by when it arrives. If only a finite number of times are distinguishable, first optimize a network whose activations already lie on that grid. In Corollary 1 and Equations 55–62, rounding a threshold crossing up to the next clock tick corresponds to rounding an activation down. Rebuttal Appendix G, Algorithm 1 maps quantizer scale, zero point and level count to neuron parameters. Appendix E adds nonlinear operations, and Appendix F discloses author LLM use for editing.

[uzd3](https://openreview.net/forum?id=zrGcuTNwu1&noteId=hsrTfFFJ0f) asks how this differs from older conversions and which layers are actually quantized. The [implementation reply](https://openreview.net/forum?id=zrGcuTNwu1&noteId=ZVD6DnhT9j) specifies static PrefixQuant plus nonlinear layers. That qualification matters. Table 1’s LLaMA-2-7B average at 64 time positions is 68.66 versus 68.88 for W6A6 PrefixQuant. This is close numerical performance. Exact agreement of corresponding scalar operations would require an identical reference implementation including nonlinearities, precision, rounding and clipping. The [hardware rationale](https://openreview.net/forum?id=zrGcuTNwu1&noteId=B5P0pleQiv) and [acknowledged absence of measurements](https://openreview.net/forum?id=zrGcuTNwu1&noteId=76r67tsnc3) put system savings in a different category.

## When an upper bound gets mistaken for an explanation

[Rkrn](https://openreview.net/forum?id=zrGcuTNwu1&noteId=Z6EaFq7xuj) asks what is new beyond discretizing an earlier derivation, calls for predicted versus observed error, and seeks a matched baseline. The [updated comparisons](https://openreview.net/forum?id=zrGcuTNwu1&noteId=VA7DCVG2TV) include TTFSFormer at 64 and additional 13B results. The [bit-width clarification](https://openreview.net/forum?id=zrGcuTNwu1&noteId=PjB2flFMe2) gives 2ⁿ possible times. Corollary 1 actually uses endpoints 0 through 2ⁿ−1 inclusive. Distinguish slots from elapsed intervals and recognize that the precision sweep changes both.

The [theory reply](https://openreview.net/forum?id=zrGcuTNwu1&noteId=tCCW3WrfMo) attributes limited scaling gains to accumulated error. Appendix C explicitly assumes equal inputs to each compared layer. Equation 51 sums local errors. It does not propagate an early discrepancy through later weights or predict task accuracy. A growing upper bound permits larger error without requiring it. In Table 3 both models’ reported averages even dip slightly from 256 to 1,024. Check the 7B 256 row separately, where the extracted ARC-Challenge value duplicates HellaSwag and the listed average does not follow.

[EyDs](https://openreview.net/forum?id=zrGcuTNwu1&noteId=f8c5P4nIMA) obtains a [layer plot](https://openreview.net/forum?id=zrGcuTNwu1&noteId=pqLENdh4aO), [other decoders](https://openreview.net/forum?id=zrGcuTNwu1&noteId=Y6Q6tvcytB) and [medium windows](https://openreview.net/forum?id=zrGcuTNwu1&noteId=hAXNBxhrvN) in Figures 6 and Tables 5–7. These address breadth, leaving tightness and energy open. Mistral PTB perplexities exceeding 1,300 in the W4A4 pair show how conversion can closely track an already degraded source.

[M5Md](https://openreview.net/forum?id=zrGcuTNwu1&noteId=oD1rAd3NTS) asks where the cost of representing time goes. [Layer dependencies](https://openreview.net/forum?id=zrGcuTNwu1&noteId=F5GeoqKS1W) constrain parallelism. [Pre-scaled weights and timestamp packets](https://openreview.net/forum?id=zrGcuTNwu1&noteId=PZc8KdOJQh) answer two objections, but a step function can remain active after the event. Count actual conditional additions, routing, static power and nonlinear work per token before inferring joules from spike count. The [energy reply](https://openreview.net/forum?id=zrGcuTNwu1&noteId=18ZmOdzqww) and [references](https://openreview.net/forum?id=zrGcuTNwu1&noteId=ljLTdN20j0) offer no matched measurement. The [authors’ summary](https://openreview.net/forum?id=zrGcuTNwu1&noteId=jdQiUTImrl) records no reviewer updates. The [chair](https://openreview.net/forum?id=zrGcuTNwu1&noteId=rOPfvEg66r) finds the practical advantage and novelty unresolved.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [uzd3](https://openreview.net/forum?id=zrGcuTNwu1&noteId=hsrTfFFJ0f) | 60 | substantive | Identifies prior quantized conversion and seeks precise nonlinear coverage. Treats benchmark agreement as stronger theoretical confirmation than it is. |
| [Rkrn](https://openreview.net/forum?id=zrGcuTNwu1&noteId=Z6EaFq7xuj) | 70 | substantive | Connects the prior theorem, quantizer identity and matched window. Requests larger scale without specifying the predicted threshold. |
| [EyDs](https://openreview.net/forum?id=zrGcuTNwu1&noteId=f8c5P4nIMA) | 60 | substantive | Distinguishes tightness from error existence and asks for intermediate windows. Time-step accumulation is less apt for a single firing time. |
| [M5Md](https://openreview.net/forum?id=zrGcuTNwu1&noteId=oD1rAd3NTS) | 70 | substantive | Traces storage, routing and arithmetic through Equation 7 and the nonlinear appendix. The one-hot cost is conditional and compact time encoding is possible. |

<!-- checked pages=1-29 reviews=all discussion=all -->
