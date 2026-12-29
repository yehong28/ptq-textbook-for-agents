# Quantization Meets Sparsification for Faster Image Generation
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=SLBcDQvBbh) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=SLBcDQvBbh&noteId=XNvDVoR6q0)

## Where do the extra memory transfers go?

[Sections 3.1–3.2](https://openreview.net/pdf?id=SLBcDQvBbh#page=4) describe an offline mask, FP8 weight quantization followed by compression to two entries per four, and dynamic activation quantization before GEMM. [Figure 5](https://openreview.net/pdf?id=SLBcDQvBbh#page=6) resolves an ambiguity in the per-token terminology on p. 3. Weight scales index output channels and activation scales index input rows. Their outer product can be applied to FP32 accumulators after the reduction. This relies on both scales being constant along the contraction dimension. The same fusion would need modification for groups along that dimension.

On the targeted sparse MMA path, weights must occupy the first operand. Swapping operands produces the transpose of the desired output. QuaSpa preloads scales, rescales in registers and stages output through shared memory for coalesced stores. [Figure 8](https://openreview.net/pdf?id=SLBcDQvBbh#page=9) separately times naive, fused and shared-memory variants. [Section 4.1](https://openreview.net/pdf?id=SLBcDQvBbh#page=7) specifies image-side multimodal and all single-stream GEMMs on FLUX.1-dev and grouped MLP GEMMs on a closed MoE. The text branch receives little attention because the authors claim pruning it is costly in quality. No corresponding sensitivity curve appears.

## Four reviews and no rebuttal

* [CkCN](https://openreview.net/forum?id=SLBcDQvBbh&noteId=TU1RJAHMWp) asks for exact quantization granularity, symmetry, other precisions, patterns and the evaluation set. Figure 5 supplies the scale axes and [p. 8](https://openreview.net/pdf?id=SLBcDQvBbh#page=8) names MS-COCO. Specific FP8 scaling rules, prompt count and support for other patterns remain unclear. The fixed pattern has a hardware rationale.
* [hU37](https://openreview.net/forum?id=SLBcDQvBbh&noteId=fSerjbr6li) distinguishes single-step time from images per second under a fixed sampler, guidance, batch and repeated seeds. They also ask for detail and lettering checks, a strong sparse-library baseline, block versus token scaling, failure cases and code. These identify three independent claims about kernel speed, service throughput and semantic fidelity. Each needs a different measurement.
* [LEXr](https://openreview.net/forum?id=SLBcDQvBbh&noteId=0HKGcJweki) locates novelty in fusion and asks for a matched vendor sparse quantized path, pruning and comparator definitions, captions, FID and tests alongside caching or outside DiTs. The direct library comparison isolates the implementation benefit. Caching asks about a separate reduction in the number of calls.
* [n6bo](https://openreview.net/forum?id=SLBcDQvBbh&noteId=HEFjjiZOa2) favors the system while questioning error accumulation over denoising, hardware transfer, precision sensitivity and interaction with attention or routing sparsity. One correction to that review's summary matters. The masks are applied offline and the fused operation includes scale application, with dynamic activation quantization described before GEMM. The model already includes a grouped MoE example, though routing distributions and interactions are missing.

The [chair](https://openreview.net/forum?id=SLBcDQvBbh&noteId=e34OzZbTjV) found novelty, baseline coverage, generality and sampling throughput unresolved. [Appendix A](https://openreview.net/pdf?id=SLBcDQvBbh#page=14) discloses LLM assistance polishing the manuscript.

## A useful measurement exercise

[Table 1](https://openreview.net/pdf?id=SLBcDQvBbh#page=7) shows 2.16× for one down projection against dense FP8. Its stated 85.1% sparse versus 78.9% dense utilization implies 2 × .851/.789 ≈ 2.16 on the authors’ peak assumptions. Exceeding 2× here can follow from utilization alone. [Table 2](https://openreview.net/pdf?id=SLBcDQvBbh#page=8) gives 449 ms per 1024² FLUX step against 561 ms dense FP8 and 608 ms sparse BF16. The often-repeated 1.35× uses the latter denominator. Even within the table, 873/800 is only 1.09× for 4096² MoE versus FP8.

Repeat with identical masks, activation conversion, output layout and numerical checks in the competing sparse kernel. Charge metadata too. Four FP8 weights become two FP8 values plus four position bits in [Figure 4](https://openreview.net/pdf?id=SLBcDQvBbh#page=5), or 20 versus 32 bits before scale storage and padding. Then profile full generation including uncaptured work. Table 3's small changes in three aggregate scores supply no per-prompt bound on failures or full-service latency.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [CkCN](https://openreview.net/forum?id=SLBcDQvBbh&noteId=TU1RJAHMWp) | 50 | mixed | Granularity and prompt count matter. The dataset and axes are partly specified already. |
| [hU37](https://openreview.net/forum?id=SLBcDQvBbh&noteId=fSerjbr6li) | 60 | substantive | Separates step latency from repeated full sampling and asks for paired fidelity checks. There is no independent timing. |
| [LEXr](https://openreview.net/forum?id=SLBcDQvBbh&noteId=0HKGcJweki) | 60 | substantive | Identifies the missing matched sparse quantized comparator and separates it from a cache alternative. The implementation is not tested. |
| [n6bo](https://openreview.net/forum?id=SLBcDQvBbh&noteId=HEFjjiZOa2) | 50 | mixed | Asks about propagation across denoising steps but conflates offline pruning with kernel fusion. |

<!-- checked pages=1-14 reviews=all discussion=all -->
