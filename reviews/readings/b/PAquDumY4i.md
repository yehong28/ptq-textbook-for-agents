# MOSES — Geometric Preconditioning and Hybrid Quantization for Memory-Efficient LLM Optimization

Coverage | Paper: pp. 1–14, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · PAquDumY4i](https://openreview.net/pdf?id=PAquDumY4i) · [Reject](https://openreview.net/forum?id=PAquDumY4i&noteId=G0c1IQQW1x)

## What would the pipeline buy?

[Algorithm 1](https://openreview.net/pdf?id=PAquDumY4i#page=3) first applies Newton–Schulz iterations to dense gradients, tracks factored second moments of the result, rescales and clips it, then takes a moving average. [Eq. 8](https://openreview.net/pdf?id=PAquDumY4i#page=5) assigns one, four or eight bits to stored momentum according to distance from its mean. The claim is that changing the quantity being stored makes aggressive quantization less costly. [Table 1](https://openreview.net/pdf?id=PAquDumY4i#page=6) and [the adjoining Muon control](https://openreview.net/pdf?id=PAquDumY4i#page=7) are especially useful together. With the same hybrid quantizer, loss rises from 2.138 to 2.142 on MOSES and from 2.150 to 2.215 on Muon. The difference of these penalties is 0.061 under one 1.3B recipe. This supports a pipeline interaction, leaving its cause and repeatability open.

Two quantitative details merit checking independently.

- [Eq. 2](https://openreview.net/pdf?id=PAquDumY4i#page=3) normalizes by the Frobenius norm and applies x ↦ x(3−x²)/2 to each singular value five times. On [0,1] this monotone map preserves the interval, never decreases a value and increases it by at most 1.5× per iteration. The spectral condition number of a full-rank input can therefore improve by at most 1.5⁵ ≈ 7.59× in exact arithmetic. [Figure 1](https://openreview.net/pdf?id=PAquDumY4i#page=4) describes roughly 10⁵ to 10². Request the implemented iteration, precision and exact diagnostic before relying on that explanation.
- [Appendix B](https://openreview.net/pdf?id=PAquDumY4i#page=13) uses Gaussian occupancy to estimate 3.04 payload bits plus two metadata bits plus 0.15 scale bits per element. Its stated single FP16 scale per 128 entries weighted by 0.617 gives 0.077, requiring clarification of actual packing. Factor vectors and uncompressed tensors further distinguish this estimate from whole-optimizer bytes.

## What earned credit and what remained

[YkiL](https://openreview.net/forum?id=PAquDumY4i&noteId=jvJ78WL7el) valued the observed distribution change but asked whether magnitude simply predicts absolute distortion, queried the zero-bias assumption, threshold metadata, normalization, dense-layer scope and baseline identities, and requested quantized Muon under longer training. [Matched 125M runs](https://openreview.net/forum?id=PAquDumY4i&noteId=vpcCGalCdb) put eight-bit Muon at 2.257, MuonQ at 2.312 and default MOSES at 2.313. Pushing claimed compression to 20.3× costs 2.360 loss. [The reviewer remained negative](https://openreview.net/forum?id=PAquDumY4i&noteId=pJlbFFHCtq). [Authors corrected the prior-work status](https://openreview.net/forum?id=PAquDumY4i&noteId=OuQiuvyaU0) and narrowed the frequency argument. Some implementation questions remain. For instance dividing squared row statistics by their arithmetic mean in [Eq. 5](https://openreview.net/pdf?id=PAquDumY4i#page=4) does not generally give a unit geometric mean.

[SeRr](https://openreview.net/forum?id=PAquDumY4i&noteId=ypQfLfAmxn) credited the practical design and asked for more baselines, a longer run and actual error statistics. [The response](https://openreview.net/forum?id=PAquDumY4i&noteId=7LSKxJ2HVN) shows Adam-mini at 2.289 versus 2.313 on 125M, with SWAN and APOLLO-Mini trailing at lower state cost. Extending MOSES alone on 6.7B lowers validation loss from 2.395 to 2.142 at 20K steps. Four sampled matrices give cosine 0.9942 and negligible aggregate signed bias and sampled correlation. Deterministic rounding still need not obey [Appendix A’s](https://openreview.net/pdf?id=PAquDumY4i#page=12) independence and zero-mean assumptions. Nor does a filter’s frequency response classify individual coordinates by magnitude. [SeRr raised the score](https://openreview.net/forum?id=PAquDumY4i&noteId=LOXCPxARjq), [acknowledged by the authors](https://openreview.net/forum?id=PAquDumY4i&noteId=DnIxuye5BB).

[Mb2u](https://openreview.net/forum?id=PAquDumY4i&noteId=gTfDA7DSnb) praised the willingness to report a loss penalty after rate tuning. The 6.7B probe ends at 2.39 against Muon’s 2.28. [The initial reply](https://openreview.net/forum?id=PAquDumY4i&noteId=tFoNcGNjXr) clarified microbatch size, FP32 baseline optimizer states and checkpointed 13B peak memory. [The reviewer pressed](https://openreview.net/forum?id=PAquDumY4i&noteId=Wctv3VZ2DP) for Muon, sharding implications, no checkpointing, BF16 pretraining and time to equal quality. [Authors reported](https://openreview.net/forum?id=PAquDumY4i&noteId=yt49bulr9S) 33.32 versus 42.83 GiB per GPU and 92.95 versus 92.82 seconds per 13B update. BF16 fine-tuning leaves the pretraining comparison open.

[After another objection](https://openreview.net/forum?id=PAquDumY4i&noteId=4lLoGEJPFS), [authors argued feasibility](https://openreview.net/forum?id=PAquDumY4i&noteId=Gk97vwUFaI). [Mb2u requested a real boundary](https://openreview.net/forum?id=PAquDumY4i&noteId=nEpY7LERm4) allowing smaller microbatches with accumulation. [Disabling checkpointing](https://openreview.net/forum?id=PAquDumY4i&noteId=elxOJSbc1i) at eight sequences per rank produced steady MOSES training at 58.39 GiB allocated, while Muon and Adam ran out on step two. [The reviewer accepted a possible edge case](https://openreview.net/forum?id=PAquDumY4i&noteId=aCVhFvTXGn) while questioning the transient peak. [Authors retained the narrower trade-off claim](https://openreview.net/forum?id=PAquDumY4i&noteId=oqDP6lmAIQ).

## What travels

[The chair](https://openreview.net/forum?id=PAquDumY4i&noteId=dzmFvC4jju) credited the concrete fit result but retained concerns about MuonQ, duration, error assumptions and cost to parity. Preserve the textbook’s distinction between fitting one configuration and enabling a workload. First reproduce the transient allocation peak. Then let both optimizers choose checkpointing and microbatch size under a common memory ceiling and global batch. Measure total tokens and elapsed time to a prespecified loss, including failed attempts.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [YkiL](https://openreview.net/forum?id=PAquDumY4i&noteId=jvJ78WL7el) | 70 | substantive | Tests whether magnitude alone predicts absolute error and revisits how the assumptions fit real arithmetic. |
| [SeRr](https://openreview.net/forum?id=PAquDumY4i&noteId=ypQfLfAmxn) | 60 | substantive | Requests measured errors alongside longer runs and competing methods. The reason for the upgrade remains broad. |
| [Mb2u](https://openreview.net/forum?id=PAquDumY4i&noteId=gTfDA7DSnb) | 70 | substantive | Gives weight to the reported loss after tuning and weighs the method against competing practical choices in discussion. |

<!-- checked pages=1-14 reviews=all discussion=all -->
