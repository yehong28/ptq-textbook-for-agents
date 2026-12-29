# KVTQ — Compressing the KV Cache to Hardware Efficient Ternary Digits by Fine-Grained Dynamic Quantization

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 7 author replies and 7 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eZAlb8fX5y#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=eZAlb8fX5y) · [Chair](https://openreview.net/forum?id=eZAlb8fX5y&noteId=j5v80bsuD8) · [Reject](https://openreview.net/forum?id=eZAlb8fX5y&noteId=GoXCOue0Qi)

## Keep the allocation experiment even if the accelerator never arrives

In §3.4 (p. 5), two intuitions compete. The query-key dot product is scaled before softmax, which might hide perturbations to keys. But keys span a wider numerical range, which makes a symmetric per-head quantizer coarser. Swapping the same total number of bits across keys and values tests the net effect. For LLaMA-7B, four bits on keys and three on values yield WikiText-2 perplexity 5.9258, versus 7.3594 with the reverse allocation. Table 2 (p. 8) repeats the direction across both model series. Tables 4–5 (p. 12) include one-sided and coarser tests. At per-token granularity LLaMA-30B ties at 4.2461 for the swapped 4/8-bit pair. Treat the preference as conditional on model and grouping.

KVTQ then uses a different representation. For each arriving head, scale by its maximum absolute entry, round to a ternary digit, subtract the reconstruction and repeat on the residual. Equations 4–5 (p. 7) give the first two steps. Keys get four such planes and values get three. Table 1 improves over dynamic four-bit integers for LLaMA, with 5.7930 versus 5.8438 for 7B. For OPT-6.7B the order reverses, 10.9609 versus 10.9219. Neither comparison fixes stored bytes.

## Where the reviewers changed the claim

[gbCq](https://openreview.net/forum?id=eZAlb8fX5y&noteId=LKqOhq8Poq) and [ZD7v](https://openreview.net/forum?id=eZAlb8fX5y&noteId=nHMrAYJw6k) question inheritance from ABC-Net, nominal precision, dynamic overhead and measured memory and latency. The [first answer](https://openreview.net/forum?id=eZAlb8fX5y&noteId=O76cG9hYio) distinguishes a binary training precedent from ternary residual coding at inference. With direct two-bit storage, the pair consumes fourteen bits before scales against eight for K4/V4. The [second](https://openreview.net/forum?id=eZAlb8fX5y&noteId=388zFXlHag) explains that only the incoming token needs quantization. This addresses the fear of rescanning all history. It leaves the cost of several reductions per head unmeasured.

[nvar](https://openreview.net/forum?id=eZAlb8fX5y&noteId=jVUhDEL6wU) estimates 86.6% zeros when a centered Gaussian's clipping threshold is three standard deviations and asks about sparse attention. The [reply](https://openreview.net/forum?id=eZAlb8fX5y&noteId=4nzFMnDBrs) points to denser residual planes in Table 3. Zero coordinates neither remove a full token nor guarantee zero attention after softmax. A useful comparison would match the cache bytes of token eviction and residual coding. [iUPn](https://openreview.net/forum?id=eZAlb8fX5y&noteId=DEmTYyevOC) seeks cost and table explanations, [receives](https://openreview.net/forum?id=eZAlb8fX5y&noteId=jnUGkZzfR3) the intended connection between sensitivity and allocation, then [maintains](https://openreview.net/forum?id=eZAlb8fX5y&noteId=X0TnLYdb0w) the score without reasons despite a [chair request](https://openreview.net/forum?id=eZAlb8fX5y&noteId=dr5SkNbj6r).

[cw8R](https://openreview.net/forum?id=eZAlb8fX5y&noteId=iQ28jiWXZX) gets the [authors' operation count](https://openreview.net/forum?id=eZAlb8fX5y&noteId=NP9vx8DiH5), then [asks](https://openreview.net/forum?id=eZAlb8fX5y&noteId=2fc5lvzpsQ) how many products can actually be skipped in parallel and where ternary storage is available. The [answer](https://openreview.net/forum?id=eZAlb8fX5y&noteId=vLAodVihCx) concedes the GPU limitation. Appendix A.2 counts avoided products against explicit dequantization plus multiplication. Plane scales still require products and savings from zero coefficients require hardware support. The [revision](https://openreview.net/forum?id=eZAlb8fX5y&noteId=4XoON9WZOw) recommends K4/V4 for GPUs on p. 8. The [chair](https://openreview.net/forum?id=eZAlb8fX5y&noteId=j5v80bsuD8) finds the evidence insufficient.

A useful next paper could test whether the key preference persists under independently normalized channels. If the asymmetry shrinks, range was a plausible contributor. If it persists, measure perturbations to attention probabilities and the final weighted sum at matched reconstruction error.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gbCq](https://openreview.net/forum?id=eZAlb8fX5y&noteId=LKqOhq8Poq) | 60 | mixed | Requests measured bytes and latency. Attributes ternary coding itself to a binary precursor. |
| [ZD7v](https://openreview.net/forum?id=eZAlb8fX5y&noteId=nHMrAYJw6k) | 60 | substantive | Identifies the distinction between digit and value and the cost of computing scales. Overstates the tensor size scanned per token. |
| [cw8R](https://openreview.net/forum?id=eZAlb8fX5y&noteId=iQ28jiWXZX) | 70 | substantive | Revisits the supplied operation count in terms of parallel execution, storage cells and accelerator requirements. Actual device benefit stays unknown. |
| [iUPn](https://openreview.net/forum?id=eZAlb8fX5y&noteId=DEmTYyevOC) | 50 | mixed | Useful practical questions alongside explicit uncertainty about two tables. The unchanged score gives no evidence of which answers mattered. |
| [nvar](https://openreview.net/forum?id=eZAlb8fX5y&noteId=jVUhDEL6wU) | 70 | substantive | Works through a distributional example and proposes a sparse baseline. Assumes dynamic quantization requires retaining the original cache and overlooks residual planes. |

<!-- checked pages=1-12 reviews=all discussion=all -->
